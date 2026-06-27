import pytest
from stockbacktest.sandbox.validator import ASTValidator, ValidationResult


VALID_STRATEGY = '''
import numpy as np
import pandas as pd
from stockbacktest import Strategy, BarContext, OrderIntent

class MyStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        return []
'''

EVIL_OS = '''
import os
os.system("rm -rf /")
'''

EVIL_SUBPROCESS = '''
import subprocess
subprocess.run(["ls"])
'''

EVIL_SOCKET = '''
import socket
s = socket.socket()
'''

EVIL_OPEN = '''
with open("/etc/passwd") as f:
    pass
'''

EVIL_EXEC = '''
exec("import os")
'''

EVIL_IMPORT_AS = '''
import numpy as evil_np
from stockbacktest import Strategy, BarContext

class AliasStrategy(Strategy):
    def on_bar(self, ctx: BarContext):
        return []
'''


def test_valid_strategy_passes():
    r = ASTValidator().validate(VALID_STRATEGY)
    assert r.passed
    assert r.errors == []


def test_os_import_rejected():
    r = ASTValidator().validate(EVIL_OS)
    assert not r.passed
    assert any("os" in e for e in r.errors)


def test_subprocess_rejected():
    r = ASTValidator().validate(EVIL_SUBPROCESS)
    assert not r.passed


def test_socket_rejected():
    r = ASTValidator().validate(EVIL_SOCKET)
    assert not r.passed


def test_open_call_rejected():
    r = ASTValidator().validate(EVIL_OPEN)
    assert not r.passed


def test_exec_rejected():
    r = ASTValidator().validate(EVIL_EXEC)
    assert not r.passed


def test_alias_import_allowed_for_whitelisted():
    """白名单模块可用别名(numpy as evil_np 仍允许)。"""
    r = ASTValidator().validate(EVIL_IMPORT_AS)
    assert r.passed


def test_syntax_error_reported():
    r = ASTValidator().validate("def broken(:")
    assert not r.passed
    assert any("syntax" in e.lower() for e in r.errors)


def test_missing_strategy_subclass_rejected():
    """策略代码必须继承 Strategy。"""
    no_subclass = '''
import numpy as np
class NotAStrategy:
    def on_bar(self, ctx):
        return []
'''
    r = ASTValidator().validate(no_subclass)
    assert not r.passed
    assert any("Strategy" in e for e in r.errors)


def test_validation_result_model():
    r = ValidationResult(passed=True, errors=[])
    assert r.passed
