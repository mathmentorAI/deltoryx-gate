"""Scoped property identity, separate from a value, a mention and a proof node."""
from ..semantic.models import digest

VERSION = 'scoped-property-1'


def property_identity(item, *, goal=False):
    """The model declares co-reference. Gate supplies a deterministic scoped key."""
    if 'semantic_id' in item:
        raise ValueError('Gate assigns semantic_id. Supply concept only.')
    concept = item.get('concept')
    if concept is None:
        return {}
    if (not isinstance(concept, str) or not concept.strip() or len(concept)>128
            or concept.strip().startswith('present:')):
        raise ValueError('Expected a nonempty concept without the presence operator')
    entity = item.get('subject') if goal else item.get('entity') or item.get('subject')
    if not isinstance(entity, str) or not entity.strip():
        raise ValueError('A concept requires an explicit entity or goal subject')
    event = item.get('event')
    if event is not None and not isinstance(event, str):
        raise ValueError('Expected a text event or null')
    revision = item.get('revision' if goal else 'revision_mode', 'source')
    identity = dict(version=VERSION, entity=entity, concept=concept.strip(), event=event or '',
                    revision=revision, scope=item.get('scope', {}), conditions=item.get('conditions', []),
                    direction=item.get('direction'), anchor_reference=item.get('anchor_reference'))
    return dict(concept=identity['concept'], event=identity['event'], semantic_id=digest(identity))


def same_property(a, b):
    return bool(a.get('semantic_id')) and a['semantic_id']==b.get('semantic_id')


def same_field(a, b):
    """An explicit identity on either side requires a matching identity on both."""
    if a.get('semantic_id') or b.get('semantic_id'):
        return same_property(a, b)
    return a.get('predicate') == b.get('predicate')


def same_role(a, b):
    return str(a.get('predicate','')).startswith('present:') == str(b.get('predicate','')).startswith('present:')


def check_observation(goal, fact):
    if (goal.get('semantic_id') or fact.get('semantic_id')) and not same_property(goal, fact):
        raise ValueError('Source and goal must identify the same scoped concept and event')


def presence_step(witness, goal, facts):
    """Lower an explicit reference. Never pick an observation based on its unit."""
    if (not isinstance(witness,str) or witness not in facts
            or not str(goal.get('predicate','')).startswith('present:')
            or not goal.get('concept') or facts[witness].get('kind')!='literal'):
        raise ValueError('witness needs a present: goal with concept and a named literal')
    check_observation(property_identity(goal, goal=True), property_identity(facts[witness]))
    name = next(f'check_presence_{n}' for n in range(len(facts)+1)
                if f'check_presence_{n}' not in facts)
    return name, dict(operation='is_present',args=[witness])
