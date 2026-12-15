"""联邦切分：关系互斥、并集完整、按 seed 确定性。"""

from __future__ import annotations

from fkgb.data.splits import build_split, entity_split, relation_split


def _toy():
    train = [
        ("a", "r1", "b"), ("b", "r1", "c"), ("c", "r1", "d"),
        ("a", "r2", "c"), ("d", "r2", "e"),
        ("b", "r3", "e"), ("e", "r3", "a"),
    ]
    valid = [("a", "r1", "d"), ("c", "r2", "e")]
    test = [("b", "r2", "d"), ("e", "r1", "b")]
    return train, valid, test


def test_relation_split_is_disjoint_and_complete():
    train, valid, test = _toy()
    clients = relation_split(train, valid, test, num_clients=3, seed=42)
    all_rels = [set(c["relations"]) for c in clients]
    union = set().union(*all_rels)
    assert union == {"r1", "r2", "r3"}
    # 两两互不相交
    for i in range(len(all_rels)):
        for j in range(i + 1, len(all_rels)):
            assert all_rels[i].isdisjoint(all_rels[j])


def test_relation_split_is_deterministic():
    train, valid, test = _toy()
    a = relation_split(train, valid, test, num_clients=3, seed=42)
    b = relation_split(train, valid, test, num_clients=3, seed=42)
    assert a == b


def test_relation_split_counts_match_triples():
    train, valid, test = _toy()
    clients = relation_split(train, valid, test, num_clients=2, seed=7)
    for c in clients:
        rels = set(c["relations"])
        assert c["num_train_triples"] == sum(1 for _, r, _ in train if r in rels)
        assert c["num_test_triples"] == sum(1 for _, r, _ in test if r in rels)


def test_entity_split_assigns_each_head_once():
    train, valid, test = _toy()
    clients = entity_split(train, valid, test, num_clients=2, seed=42)
    seen = set()
    for c in clients:
        ents = set(c["entity_ids"])
        assert seen.isdisjoint(ents)
        seen |= ents
    assert seen == {h for h, _, _ in train}


def test_build_split_payload_shape():
    train, valid, test = _toy()
    payload = build_split(train, valid, test, mode="relation", num_clients=2, seed=42)
    assert payload["mode"] == "relation"
    assert payload["num_clients"] == 2 and payload["seed"] == 42
    assert payload["global"] == {
        "num_entities": 5,
        "num_relations": 3,
        "num_train_triples": 7,
        "num_valid_triples": 2,
        "num_test_triples": 2,
    }
    assert [c["client_id"] for c in payload["clients"]] == [0, 1]
