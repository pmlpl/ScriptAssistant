"""JSON 提取工具测试：容忍代码围栏与前后杂质。"""
import pytest

from app.services.llm_client import extract_json


def test_plain_json():
    assert extract_json('{"a": 1}') == {"a": 1}


def test_json_in_code_fence():
    text = '```json\n{"scenes": [{"seq": 1}]}\n```'
    assert extract_json(text) == {"scenes": [{"seq": 1}]}


def test_json_with_surrounding_text():
    text = '好的，以下是拆分结果：\n{"a": {"b": 2}}\n希望对你有帮助'
    assert extract_json(text) == {"a": {"b": 2}}


def test_no_json_raises():
    with pytest.raises(ValueError):
        extract_json("这里没有 JSON")
