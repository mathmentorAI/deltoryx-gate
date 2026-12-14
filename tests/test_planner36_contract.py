"""Engineering checks on span and fingerprint metadata only."""
from claimlayer.semantic.models import digest
from claimlayer.v4.selector_alignment import literal_anchor, translate


def test_anchor_is_unique_whole_word_in_shared_revision():
    a = dict(document_id='d',revision=1,start=0,end=16,quote='red red redstock')
    b = dict(a,start=4,quote=a['quote'][4:])
    assert literal_anchor(a,b,'red') == 4
    assert literal_anchor(a,a,'red') is None
    assert literal_anchor(a,dict(b,revision=2),'red') is None
    assert literal_anchor(a,dict(b,start=8,quote='redstock'),'red') is None
    assert literal_anchor(a,dict(b,document_id='e'),'red') is None


def metadata(keys, other='unchanged'):
    form = dict(guards=keys, other=other)
    return dict(form=form, fingerprint=digest(form))


def test_guard_substitution_is_bijective_and_preserves_every_other_field():
    old, new = metadata(['a','z']), metadata(['b','z'])
    link = dict(old_key='a',new_key='b')
    assert translate(old,new,[link])
    assert not translate(old,new,[link,link])
    assert not translate(old,new,[link,dict(old_key='z',new_key='b')])
    assert not translate(old,metadata(['b','z'],'changed'),[link])
    assert not translate(old,metadata(['b']),[link])
    assert not translate(old,dict(new,fingerprint='stale'),[link])
    assert not translate(dict(old,fingerprint='stale'),new,[link])
    assert not translate(metadata(['a','a']),metadata(['b','b']),[link])
