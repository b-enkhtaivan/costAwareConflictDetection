from bigdata2026.datasets.jqara import load_jqara


def test_load_jqara_jsonl(tmp_path):
    p = tmp_path / "mini.jsonl"
    p.write_text(
        "\n".join(
            [
                '{"id":"1","text":"東京は日本の首都である。"}',
                '{"id":"2","text":"東京は日本の首都ではない。","orig_id":"1"}',
                '{"id":"3","text":"富士山は静岡県と山梨県にまたがる。"}',
            ]
        ),
        encoding="utf-8",
    )
    ds = load_jqara(p)
    assert len(ds.records) == 3
    assert len(ds.gold_pairs) == 1
    g = ds.gold_pairs[0]
    assert {g.id_a, g.id_b} == {"1", "2"}
