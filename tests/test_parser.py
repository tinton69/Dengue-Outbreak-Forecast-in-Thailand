from dengue.moh_parser import rows


def paragraph(cells):
    return r"\pard\plain\tqc\tx795{" + "".join(
        rf"\plain\tab\fs24\f1\cf0\cb1 {c}" for c in cells) + r"{\fs37\par}}"


def test_reads_name_total_and_monthly_cases_not_deaths():
    pairs = [78, 1] + [v for month in range(1, 13) for v in (month, 99)]
    text = paragraph(["Chiang Mai"] + pairs)
    assert list(rows(text)) == [("Chiang Mai", 78, list(range(1, 13)))]


def test_skips_header_rows():
    text = paragraph(["Reporting areas", "Total", "Jan"]) + paragraph(["case", "death"] * 13)
    assert list(rows(text)) == []
