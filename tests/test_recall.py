from uuid import uuid4

from raf_adk.memory.postgres import merge_hits
from raf_adk.types import RecallHit


def test_merge_prefers_a_row_found_both_ways_and_caps():
    shared = uuid4()
    lexical_only = uuid4()
    semantic_only = uuid4()
    extra = uuid4()
    lexical = [
        RecallHit(source="memory", id=shared, text="shared", score=10),
        RecallHit(source="memory", id=lexical_only, text="lexical", score=8),
        RecallHit(source="memory", id=extra, text="extra", score=1),
    ]
    semantic = [
        RecallHit(source="memory", id=shared, text="shared", score=0.2),
        RecallHit(source="memory", id=semantic_only, text="semantic", score=0.9),
    ]
    merged = merge_hits(lexical, semantic, k=2)
    assert [hit.id for hit in merged] == [shared, semantic_only]
