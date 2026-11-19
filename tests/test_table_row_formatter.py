from app.splitters.table_row_formatter import label_table_row


def test_equal_width_row_pairs_headers_with_values() -> None:
    header = "分类 | 人员 | 动车D"
    row = "竞争性科研经费 | 其他人员 | 一等座/动卧"

    assert label_table_row(header, row) == (
        "分类：竞争性科研经费 | 人员：其他人员 | 动车D：一等座/动卧"
    )


def test_short_note_row_keeps_original_text() -> None:
    header = (
        "费用类别 | 分类 | 人员岗位职级 | 飞机 | 高铁/城际G/C | "
        "动车D | 直达/特快Z/T | 快速K | 轮船"
    )
    note = (
        "城市间交通费标准 | 特别提醒 | "
        "出行人员应选择经济便捷高效的交通工具"
    )

    assert label_table_row(header, note) == note
