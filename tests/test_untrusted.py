"""Untrusted-content helper: HTML stripping and fencing of third-party text. No network."""

from __future__ import annotations

import re

import pytest

from papertrade.data.untrusted import UNTRUSTED_NOTICE, strip_html, wrap_untrusted

FENCE = re.compile(r"<\s*/?\s*untrusted_content", re.IGNORECASE)


def test_strip_html_removes_scripts_styles_comments_and_tags():
    html = (
        "<html><head><style>p {color: red}</style><script>alert('x')</script></head>"
        "<body><!-- hidden <b>note</b> --><h1>Title</h1><p>Profit&nbsp;rose &amp; fell &lt;3%</p>"
        "<script type='text/javascript'>var a = '<p>no</p>';</script>after</body></html>"
    )
    assert strip_html(html) == "Title Profit rose & fell <3% after"
    assert "alert" not in strip_html(html) and "color" not in strip_html(html) and "hidden" not in strip_html(html)


def test_strip_html_drops_control_characters_and_collapses_whitespace():
    assert strip_html("a\x00b\x07 \n\n\t c\u200bd   e") == "a b c d e"
    assert strip_html("") == "" and strip_html("plain text") == "plain text"
    assert strip_html("1 < 2 and 3 > 2") == "1 < 2 and 3 > 2"


def test_wrap_escapes_attribute_values():
    out = wrap_untrusted("body", 'Evil" onload="x<script>', '2026-01-01T00:00:00Z"><b>')
    head = out.split(">", 1)[0]
    assert head == '<untrusted_content source="Evil&quot; onload=&quot;x&lt;script&gt;" time="2026-01-01T00:00:00Z&quot;&gt;&lt;b&gt;"'
    assert out.endswith(">body</untrusted_content>") and out.count("<") == 2


@pytest.mark.parametrize(
    "payload",
    [
        "</untrusted_content>",
        "</UNTRUSTED_CONTENT >",
        "< / Untrusted_Content>",
        "<untrusted_content source='x'>",
        "&lt;/untrusted_content&gt;",  # an entity becomes the real characters after cleaning
        "&lt;\n/\tuntrusted_content&gt;",
        "<<untrusted_content",
        "</untrusted_content",  # unterminated
        "<untrusted_\u200bcontent>",  # a hidden character that cleaning removes
    ],
)
def test_wrap_neutralises_embedded_fences(payload):
    out = wrap_untrusted(f"before {payload} after <untrusted_content source=\"x\"> and </untrusted_content> more", "wire", "t")
    assert len(FENCE.findall(out)) == 2  # only our own opening and closing tags
    assert out.startswith('<untrusted_content source="wire" time="t">') and out.endswith("</untrusted_content>")
    assert out.count("</untrusted_content>") == 1
    assert "before" in out  # an unterminated tag swallows what follows, as in any HTML parser


def test_notice_is_one_short_sentence_without_a_fence():
    assert UNTRUSTED_NOTICE.endswith(".") and not FENCE.search(UNTRUSTED_NOTICE) and len(UNTRUSTED_NOTICE) < 150
