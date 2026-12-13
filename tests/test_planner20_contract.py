"""Projection and response contract checks only."""
import pytest
from claimlayer.v4.obligations import review_findings, review_payload


def test_goal_signature_excludes_claim_and_answer():
    result = review_payload(
        {'original_claim':'private', 'sources':[]},
        {'goals':[dict(goal_id='a', value='private', predicate='size', unit='m',
                       original_quote='private', polarity=-1, conditions=['if present'])],
         'claim_coverage':{'uncovered_spans':['private']}},
        {'admitted':[]}, {'goals':[], 'assumptions':['private']})
    assert 'private' not in str(result)
    assert result['questions']==[dict(goal_id='a', predicate='size', unit='m', conditions=['if present'])]


@pytest.mark.parametrize('bad', [dict(kind='discrepancy'), dict(quote='absent'),
                                  dict(document_id='wrong'), dict(field=''),dict(extra='x')])
def test_review_contract(bad):
    sources = [{'document':dict(document_id='s',text='source excerpt')}]
    issue = dict(kind='scope', field='a', document_id='s', quote='excerpt', description='scope')
    assert review_findings({'issues':[issue]}, sources)==[issue]
    with pytest.raises(ValueError):
        review_findings({'issues':[{**issue,**bad}]}, sources)
