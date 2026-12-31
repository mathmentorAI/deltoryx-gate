"""Compile a named, declarative proof into the existing Gate layer contracts."""
import ast
from decimal import Decimal
import math
import re
from graphlib import CycleError, TopologicalSorter

from ..semantic.models import canonical
from .contracts import ContractError
from .semantic_identity import presence_step
from .reconstruction import EXPRESSION_PRIMITIVES

VERSION = 'named-proof-1'


def fail(message):
    raise ContractError('INVALID_INTERMEDIATE_PROOF', message, 'planning')


def symbol(value):
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,62}', value):
        fail(f'Expected a short symbolic name, got {value!r}')
    return value


def sequence(items, limit=256):
    if not isinstance(items, list) or len(items) > limit:
        fail(f'Expected a list of at most {limit} entries')
    return items


def index(items):
    result = {}
    for item in sequence(items):
        if not isinstance(item, dict):
            fail('Expected named objects')
        name = symbol(item.get('name'))
        if name in result:
            fail(f'Duplicate name {name}')
        result[name] = item
    return result


def dependency_order(edges):
    unknown = set().union(*edges.values()) - edges.keys()
    if unknown:
        fail(f'Undefined references {sorted(unknown)}')
    try:
        order = list(TopologicalSorter({k:sorted(edges[k]) for k in sorted(edges)}).static_order())
    except CycleError as exc:
        fail(f'Cyclic dependencies {exc.args[1]}')
    sinks = edges.keys() - set().union(*edges.values())
    if len(sinks) != 1:
        fail(
            f'Expected one final step, found {sorted(sinks)}. '
            'Connect every intermediate step to the final calculation (for example via choose(...) '
            'for a computed branch selector) or remove unused steps.'
        )
    return order


def formula_tree(text, *, allow_quantity=False, allow_scalar=False, step_name=None):
    """Parse a bounded expression into data. No evaluation, attributes or arbitrary calls."""
    prefix = f'{step_name}: ' if step_name else ''
    if not isinstance(text, str) or len(text) > 4096:
        fail(f'{prefix}Expected a formula string of at most 4096 characters')
    try:
        text = text.strip()
        root = ast.parse(text, mode='eval').body
    except SyntaxError as exc:
        detail = f' ({exc.msg})' if exc.msg else ''
        if_hint = 'Do not use if(cond, a, b) (if is a keyword); use choose(cond, a, b) or cases(cond, a, b). ' if re.search(r'\bif\s*\(', text) else ''
        fail(
            f'{prefix}Invalid formula syntax{detail}. {if_hint}'
            'Use named inputs, arithmetic, qty(number,"unit"), and/or/not, '
            'or flat cases(cond1, val1, cond2, val2, ..., default) instead of deeply nested choose(...).'
        )
    except (ValueError, RecursionError):
        fail(
            f'{prefix}Invalid formula syntax. '
            'Use named inputs, arithmetic, qty(number,"unit"), and/or/not, '
            'or flat cases(cond1, val1, cond2, val2, ..., default) instead of deeply nested choose(...).'
        )
    if sum(1 for _ in ast.walk(root)) > 600:
        fail(f'{prefix}Formula too large')
    inputs = []
    operators = {ast.Add:'add', ast.Sub:'sub', ast.Mult:'mul', ast.Div:'div',
                 ast.Gt:'gt', ast.GtE:'ge', ast.Lt:'lt', ast.LtE:'le', ast.Eq:'eq', ast.NotEq:'ne'}
    aliases = {'choose':'if', 'both':'and', 'either':'or', 'invert':'not', 'log':'ln'}

    def _numeric_literal(node):
        sign = 1
        target = node
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            sign = -1
            target = node.operand
        if isinstance(target, ast.Constant) and type(target.value) in (int, float):
            if isinstance(target.value, float) and not math.isfinite(target.value):
                fail(f'{prefix}Nonfinite constant')
            segment = ast.get_source_segment(text, target)
            if type(target.value) is float and segment is not None and Decimal(segment) != Decimal(str(target.value)):
                fail(f'{prefix}Lossy decimal literal. Express the constant as an exact ratio of integers.')
            return True, (-target.value if sign < 0 else target.value)
        return False, None

    def visit(node, depth=0):
        if depth > 24:
            fail(f'{prefix}Formula too deep')
        child = lambda x: visit(x, depth+1)
        if isinstance(node, ast.Name):
            name = symbol(node.id)
            if name not in inputs:
                inputs.append(name)
            return {'input':name}
        if isinstance(node, ast.Constant) and type(node.value) in (str,int,float,bool):
            if isinstance(node.value,float) and not math.isfinite(node.value):
                fail(f'{prefix}Nonfinite constant')
            if type(node.value) is float and Decimal(ast.get_source_segment(text,node)) != Decimal(str(node.value)):
                fail(f'{prefix}Lossy decimal literal. Express the constant as an exact ratio of integers.')
            return {'const':node.value}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return {'op':'neg','args':[child(node.operand)]}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return {'op':'not','args':[child(node.operand)]}
        if isinstance(node, ast.BoolOp) and isinstance(node.op, (ast.And, ast.Or)):
            op_name = 'and' if isinstance(node.op, ast.And) else 'or'
            return {'op':op_name,'args':[child(v) for v in node.values]}
        if isinstance(node, ast.IfExp):
            return {'op':'if','args':[child(node.test), child(node.body), child(node.orelse)]}
        if (isinstance(node, ast.BinOp) and isinstance(node.op,ast.Pow)
                and isinstance(node.left,ast.Name) and isinstance(node.right,ast.Constant)
                and type(node.right.value) is int and 2 <= node.right.value <= 8):
            return {'op':'mul','args':[child(node.left) for _ in range(node.right.value)]}
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            return {'op': 'pow', 'args': [child(node.left), child(node.right)]}
        if isinstance(node, ast.BinOp) and type(node.op) in operators:
            return {'op':operators[type(node.op)],'args':[child(node.left),child(node.right)]}
        if isinstance(node, ast.Compare) and node.ops and all(type(op) in operators for op in node.ops):
            if len(node.ops) == 1:
                return {'op':operators[type(node.ops[0])],'args':[child(node.left),child(node.comparators[0])]}
            operands = [node.left, *node.comparators]
            parts = [
                {'op':operators[type(op)],'args':[child(operands[i]), child(operands[i + 1])]}
                for i, op in enumerate(node.ops)
            ]
            return {'op':'and','args':parts}
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and not node.keywords:
            op = aliases.get(node.func.id,node.func.id)
            if op == 'cases':
                if len(node.args) < 3 or len(node.args) % 2 == 0:
                    fail(f'{prefix}cases(...) expects condition, value pairs followed by a default value')
                compiled_args = [child(arg) for arg in node.args]
                acc = compiled_args[-1]
                for i in range(len(compiled_args) - 3, -1, -2):
                    acc = {'op':'if','args':[compiled_args[i], compiled_args[i + 1], acc]}
                return acc
            if op=='qty':
                snippet = ast.get_source_segment(text, node) or 'qty(...)'
                if len(node.args)==2:
                    ok_val, num_val = _numeric_literal(node.args[0])
                    unit_arg = node.args[1]
                    if ok_val and isinstance(unit_arg, ast.Constant) and isinstance(unit_arg.value, str) and unit_arg.value.strip():
                        return {'const': num_val, 'unit': unit_arg.value}
                    if ok_val and ((isinstance(unit_arg, ast.Constant) and unit_arg.value is None)
                                   or (isinstance(unit_arg, ast.Name) and unit_arg.id == 'null')):
                        return {'const': num_val}
                fail(
                    f'{prefix}Invalid qty(...) call {snippet!r}: expected qty(number, "unit") '
                    'with a numeric literal and a quoted unit string (or write a plain number for dimensionless constants).'
                )
            if op in EXPRESSION_PRIMITIVES:
                return {'op':op,'args':[child(arg) for arg in node.args]}
            fail(
                f'{prefix}Unsupported function {node.func.id!r} in formula. '
                'Use arithmetic, comparisons, qty, choose, cases, both, either, invert, or declared primitives.'
            )
        snippet = ast.get_source_segment(text, node) or type(node).__name__
        fail(f'{prefix}Unsupported formula element {snippet!r}. Only arithmetic, comparisons, qty and declared primitives are allowed.')

    expr = visit(root)
    is_qty_literal = 'const' in expr and 'unit' in expr
    is_scalar_literal = (
        (type(expr.get('const')) in (int, float) and 'unit' not in expr)
        or (
            expr.get('op') == 'neg'
            and len(expr.get('args', [])) == 1
            and type(expr['args'][0].get('const')) in (int, float)
            and 'unit' not in expr['args'][0]
        )
    )
    if not inputs and not ((allow_quantity and is_qty_literal) or (allow_scalar and is_scalar_literal)):
        fail(f'{prefix}A formula needs a source-dependent input')
    return expr, inputs


def compile_facts(items, sources):
    facts = index(items)
    revisions = {s['document']['document_id']:s['revision'] for s in sources}
    names = {name:f'p{i}' for i,name in enumerate(sorted(facts),1)}
    records = []
    for name, fact in facts.items():
        doc = fact.get('document_id')
        if not isinstance(doc,str) or doc not in revisions:
            fail(f'{name}: unknown document')
        if fact.get('revision') not in (None,revisions[doc]):
            fail(f'{name}: wrong source revision')
        if 'claim_id' in fact:
            fail('Use name only. Gate assigns internal IDs.')
        if fact.get('kind')=='diff_presence' and fact.get('quote') is not None:
            fail('Diff evidence needs document lines')
        raw = {k:v for k,v in fact.items() if k!='name'}
        for opt_key in ('boolean_basis', 'basis_note', 'default_rule_id'):
            if opt_key in raw and isinstance(raw[opt_key], str) and not raw[opt_key].strip():
                raw[opt_key] = None
        rule_ref = raw.get('default_rule_id')
        if rule_ref is not None:
            if not isinstance(rule_ref, str) or rule_ref not in facts:
                fail(f'{name}: default_rule_id must name an existing quote fact')
            if facts[rule_ref].get('kind') != 'quote':
                fail(f'{name}: default_rule_id must reference a fact of kind quote')
            raw['default_rule_id'] = names[rule_ref]
        raw.update(claim_id=names[name],revision=revisions[doc],predicate=fact.get('predicate') or name)
        records.append(raw)
    return records, names


def _used_inside_branch(node, target, in_branch=False):
    if node.get('input') == target:
        return in_branch
    if node.get('op') == 'if' and len(node.get('args', [])) == 3:
        cond, yes, no = node['args']
        return (
            _used_inside_branch(cond, target, in_branch)
            or _used_inside_branch(yes, target, True)
            or _used_inside_branch(no, target, True)
        )
    return any(_used_inside_branch(arg, target, in_branch) for arg in node.get('args', []))


def bind_quantities(steps):
    """Inline only cited constant quantities/scalars into dependent formulas, propagating rules and applicability."""
    literals, parsed = {}, {}
    for key, step in steps.items():
        if not step.get('formula'):
            continue
        tree, args = formula_tree(step['formula'], allow_quantity=True, allow_scalar=True, step_name=key)
        parsed[key] = tree, args
        if args:
            continue
        allowed = {'name','formula','unit','rule_sources','assumptions','applicability','args','parameters','output','operation','selector_source'}
        sequence(step.get('applicability', []), 128)
        if (set(step)-allowed or step.get('unit') != tree.get('unit')
                or any(step.get(k) not in (None,[]) for k in ('args','assumptions'))
                or step.get('parameters') not in (None,{}) or step.get('output') is not None
                or step.get('operation') is not None or step.get('selector_source') is not None
                or not sequence(step.get('rule_sources'))):
            fail(f'{key}: expected a cited constant with matching unit (got unit={step.get("unit")!r}, formula_unit={tree.get("unit")!r})')
        literals[key] = tree
    if not literals:
        return steps, {}
    used = {}
    result = {}
    for key,step in steps.items():
        if key in literals:
            continue
        if key in parsed:
            tree, args = parsed[key]
            refs = [arg for arg in args if arg in literals]
            if refs:
                if not sequence(step.get('rule_sources')) or step.get('args', []) not in ([], args):
                    fail(f'{key}: a cited calculation needs a source-dependent input')
                rules = list(step['rule_sources'])
                guards = list(sequence(step.get('applicability', []), 128))
                for ref in refs:
                    for rule in steps[ref]['rule_sources']:
                        if symbol(rule) not in rules:
                            rules.append(rule)
                    ref_guards = sequence(steps[ref].get('applicability', []), 128)
                    if ref_guards:
                        if _used_inside_branch(tree, ref):
                            fail(f'{ref}: guarded constant cannot be inlined into a choose(...) branch of {key}; inline the constant directly inside choose(...)')
                        for g in ref_guards:
                            if g not in guards:
                                guards.append(g)
                if len(refs) == len(args) and not guards:
                    fail(f'{key}: a cited calculation needs a source-dependent input')
                for ref in refs:
                    used.setdefault(ref, []).append(key)
                step = dict(step, rule_sources=rules, applicability=guards, args=[a for a in args if a not in literals])
        result[key] = step
    unused = [k for k in sorted(literals) if k not in used]
    if unused:
        for u in unused:
            if steps[u].get('applicability'):
                fail(
                    f'{u}: a constant formula cannot carry applicability guards; '
                    'encode the branch inside the formula with choose(condition, yes, no) '
                    'referencing the selector fact, or cite a literal observation.'
                )
        fail('Standalone quantities must feed a source-dependent formula. Use a literal source fact for catalog inputs.')
    return result, used


def substitute_quantities(node, literals):
    if 'input' in node:
        return literals.get(node['input'],node)
    if 'args' in node:
        return dict(node,args=[substitute_quantities(x,literals) for x in node['args']])
    return node


def compile_named(raw, context):
    if set(raw)-{'facts','goals','assumptions','ambiguities','reinterpretation','patch','subjects'}:
        fail('Expected facts and goals with nested steps')
    facts, names = compile_facts(raw.get('facts'),context['sources'])
    if raw.get('subjects') is not None:
        subjects = sequence(raw['subjects'],64)
        if any(not isinstance(x,str) or not x.strip() for x in subjects):
            fail('subjects must be a list of names written in the sources')
        for fact in facts:
            if fact.get('kind','literal') in ('literal','interpreted'):
                fact['subjects'] = list(subjects)
    goals, plans, operations, trace = [], [], [], {}
    for pos, entry in enumerate(sequence(raw.get('goals'),64),1):
        if not isinstance(entry,dict) or 'goal_id' in entry:
            fail('Expected goal object without internal IDs')
        gid = f'g{pos}'
        goal = {k:v for k,v in entry.items() if k not in ('steps','missing','direct','witness','conversion_rule')}
        goal['goal_id'] = gid
        if len(raw['goals'])==1:
            goal.setdefault('original_quote',context['original_claim'])
        goals.append(goal)
        steps = index(entry.get('steps',[]))
        if names.keys() & steps.keys():
            fail(f'{gid}: step name shadows a source fact')
        missing = sequence(entry.get('missing',[]))
        direct = entry.get('direct')
        witness = entry.get('witness')
        rule = entry.get('conversion_rule')
        if rule is not None and witness is None:
            fail('conversion_rule requires a named witness')
        if witness is not None:
            if direct or steps or missing:
                fail('A witness replaces the entire presence path')
            step_name, step = presence_step(witness, goal, index(raw['facts']))
            if rule is not None:
                step['rule_sources'] = [symbol(rule)]
                step['parameters'] = {'source_equality':True}
            steps = {step_name:step}
        if direct:
            if steps or symbol(direct) not in names:
                fail('Direct reference must be a single source fact without steps')
            steps = {'direct_fact':dict(operation='identity',args=[direct])}
            if 'direct_fact' in names:
                fail('Rename the fact direct_fact')
        if not steps and not missing:
            fail(f'{gid}: supply a derivation or name missing evidence')
        original_steps = steps
        steps, bindings = bind_quantities(steps)
        literals = {k:formula_tree(original_steps[k]['formula'],allow_quantity=True,allow_scalar=True,step_name=k)[0] for k in bindings}
        local = {name:f'c{pos}_{i}' for i,name in enumerate(sorted(steps),1)}
        refs = {**names,**local}
        edges, compiled = {}, {}
        for name, item in steps.items():
            extra=set(item)-{'name','operation','args','formula','unit','parameters','output',
                             'assumptions','rule_sources','applicability','selector_source'}
            if extra:
                fail(f'{name}: unsupported step fields {sorted(extra)}')
            cid = local[name]
            sid = 's'+cid[1:]
            op, formula = item.get('operation'), item.get('formula')
            if op and (not isinstance(op,str) or op.startswith('formula_')):
                fail('Use a catalog operation or a formula, never a generated operation ID')
            if bool(op)==bool(formula):
                fail(f'{name}: choose either a catalog operation or a formula')
            args = sequence(item.get('args',[]))
            params = item.get('parameters') or {}
            if not isinstance(params,dict):
                fail(f'{name}: parameters must be an object')
            guards = []
            raw_guards = sequence(item.get('applicability', []), 128)
            for guard in raw_guards:
                if not isinstance(guard, dict) or set(guard) != {'fact', 'operator', 'value', 'unit'}:
                    fail('Each applicability check requires fact, operator, value and unit')
                key = symbol(guard['fact'])
                if key not in names:
                    fail(f'{name}: undefined selector {key}')
                guards.append(dict(fact_id=names[key], operator=guard['operator'], value=guard['value'], unit=guard['unit']))
            if formula:
                expr, inferred = formula_tree(formula, step_name=name)
                if literals:
                    expr = substitute_quantities(expr, literals)
                    inferred = [a for a in inferred if a not in literals]
                if not inferred:
                    if not raw_guards:
                        fail(f'{name}: a cited calculation needs a source-dependent input')
                    if params or args:
                        fail(f'{name}: omit args and parameters on formulas')
                    sorted_guards = sorted(
                        raw_guards,
                        key=lambda g: (
                            symbol(g['fact']),
                            g['operator'],
                            canonical(g['value']),
                            '' if g['unit'] is None else str(g['unit']),
                        ),
                    )
                    cond_nodes, seen_guards = [], set()
                    for g in sorted_guards:
                        op_g = g['operator']
                        if op_g not in ('eq', 'ne', 'lt', 'le', 'gt', 'ge'):
                            fail(f'{name}: unsupported applicability operator {op_g!r}')
                        sig = (symbol(g['fact']), op_g, canonical(g['value']), g['unit'])
                        if sig in seen_guards:
                            continue
                        seen_guards.add(sig)
                        rhs = {'const': g['value'], **({'unit': g['unit']} if g['unit'] is not None else {})}
                        cond_nodes.append({'op': op_g, 'args': [{'input': symbol(g['fact'])}, rhs]})
                    cond_ast = {'op': 'and', 'args': cond_nodes} if len(cond_nodes) > 1 else cond_nodes[0]
                    expr = {'op': 'if', 'args': [cond_ast, expr, expr]}
                    inferred = sorted({symbol(g['fact']) for g in raw_guards})
                elif params or (args and args != inferred):
                    fail(f'{name}: omit args and parameters on formulas')
                args = inferred
                op = 'formula_' + cid
                operations.append(dict(name=op, description=formula, inputs=args, expression=expr,
                                       output_type='any', output_unit=item.get('unit')))
            elif not isinstance(op, str) or not args:
                fail(f'{name}: expected an operation and named arguments')
            elif op == 'unit_conversion' and item.get('unit'):
                if params.get('target_unit', item['unit']) != item['unit']:
                    fail('Conflicting conversion units')
                params = {**params, 'target_unit': item['unit']}
            rules = [symbol(r) for r in sequence(item.get('rule_sources', []))]
            if formula and not rules:
                fail(f'{name}: a formula requires rule_sources naming quote facts')
            if op == 'unit_conversion' and (params.get('scale') is not None or params.get('offset') is not None) and not rules:
                fail(f'{name}: parametric unit_conversion with scale/offset requires rule_sources naming quote facts')
            for arg in args:
                if symbol(arg) not in refs:
                    fail(f'{name}: undefined input {arg}')
            if set(rules)-names.keys():
                fail(f'{name}: undefined rule {sorted(set(rules)-names.keys())}')
            edges[name] = set(args) & steps.keys()
            compiled[name] = dict(step_id=sid,operation=op,premises=[refs[a] for a in args],
                                  conclusion_id=cid,parameters=params,output=item.get('output'),
                                  assumptions=sequence(item.get('assumptions',[])),
                                  applicability=guards,rule_sources=[names[r] for r in rules])
            source = item.get('selector_source')
            if source is not None:
                if not formula or symbol(source) not in names:
                    fail(f'{name}: selector_source requires a named observation and a formula')
                compiled[name]['selector_source'] = names[source]
        order = dependency_order(edges) if edges else []
        for name in order:
            step = compiled[name]
            if step['output'] is None and step['operation'].startswith('formula_') and name!=order[-1]:
                step['output'] = dict(subject=goal.get('subject'),predicate=name,revision=goal.get('revision','source'),
                                      conditions=goal.get('conditions',[]),scope=goal.get('scope',{}))
        trace[gid] = dict(bound_quantities=bindings, order=order, conclusions=local, steps={k:v['step_id'] for k,v in compiled.items()})
        plans.append(dict(goal_id=gid,steps=[compiled[n] for n in order],missing_premises=missing,
                          conclusion_id=local[order[-1]] if order else None))
    result = dict(task=dict(goals=goals,ambiguities=raw.get('ambiguities',[])),premises=facts,
                  proposed_operations=operations,plans=plans,assumptions=raw.get('assumptions',[]),
                  reinterpretation=raw.get('reinterpretation',False))
    return result, dict(version=VERSION,facts=names,goals=trace)


def merge_named(base, patch):
    """An explicit patch may reference only previously checked source facts."""
    if set(patch)-{'patch','reuse_facts','facts','goals','assumptions','ambiguities','reinterpretation','subjects'}:
        fail('A repair patch requires complete goals and a list of validated fact names')
    available = index(base['facts'])
    names = [symbol(n) for n in sequence(patch.get('reuse_facts'))]
    if not names or len(set(names)) != len(names) or set(names)-available.keys():
        fail('Only unique validated fact names may be reused')
    supplied = index(patch.get('facts', []))
    if set(names) & supplied.keys():
        fail('A reused fact cannot also be supplied')
    return {**{k:v for k,v in patch.items() if k not in ('patch','reuse_facts')},
            'facts':[available[n] for n in names]+list(supplied.values())}
