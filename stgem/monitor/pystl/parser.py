from antlr4.CommonTokenStream import CommonTokenStream
from antlr4.InputStream import InputStream
from antlr4.Token import CommonToken, Token
from antlr4.error.ErrorListener import ErrorListener

from stgem.monitor.pystl.stlLexer import stlLexer as Lexer
from stgem.monitor.pystl.stlParser import stlParser as Parser
from stgem.monitor.pystl.visitor import stlParserVisitor as Visitor


class STLSyntaxError(ValueError):
    """The formula is not valid STL."""


class _RaisingErrorListener(ErrorListener):
    """ANTLR's default listener only prints to stderr and lets the parser
    "recover", which silently turns e.g. "x > 0 andd y > 0" into "x > 0"."""

    def __init__(self, formula):
        super().__init__()
        self.formula = formula

    def syntaxError(self, recognizer, offendingSymbol, line, column, msg, e):  # noqa: N802 # pylint: disable=too-many-arguments,too-many-positional-arguments
        raise STLSyntaxError(f"Syntax error in STL formula {self.formula!r} at position {column}: {msg}")


class _SubtractionAwareLexer(Lexer):
    """The NUMBER token includes an optional leading minus, so "x-1" lexes as
    NAME NUMBER(-1). After an operand (a name, a number, a closing parenthesis
    or a closing |...|) such a minus is subtraction: emit MINUS NUMBER(1)."""

    def __init__(self, input_stream):
        super().__init__(input_stream)
        self._pending = []
        self._previous_type = None
        self._open_bars = 0

    def _ends_operand(self):
        if self._previous_type in (Lexer.NAME, Lexer.NUMBER, Lexer.RPAREN):
            return True
        # A '|' that closed an absolute value (no bars left open) ends an operand.
        return self._previous_type == Lexer.VBAR and self._open_bars == 0

    def nextToken(self):  # noqa: N802
        token = self._pending.pop(0) if self._pending else super().nextToken()
        if token.type == Lexer.NUMBER and token.text.startswith("-") and self._ends_operand():
            minus = CommonToken(token.source, Lexer.MINUS, token.channel, token.start, token.start)
            minus.text = "-"
            minus.line, minus.column = token.line, token.column
            number = CommonToken(token.source, Lexer.NUMBER, token.channel, token.start + 1, token.stop)
            number.text = token.text[1:]
            number.line, number.column = token.line, token.column + 1
            self._pending.insert(0, number)
            token = minus
        if token.type == Lexer.VBAR:
            self._open_bars = 0 if self._open_bars else 1
        if token.type != Token.EOF:
            self._previous_type = token.type
        return token


def parse(phi):
    """ parses a string containing a formula into an equivalent STL structure

    Raises STLSyntaxError (a ValueError) if the formula is not valid STL.
    """
    input_stream = InputStream(phi)
    listener = _RaisingErrorListener(phi)

    lexer = _SubtractionAwareLexer(input_stream)
    lexer.removeErrorListeners()
    lexer.addErrorListener(listener)
    stream = CommonTokenStream(lexer)

    parser = Parser(stream)
    parser.removeErrorListeners()
    parser.addErrorListener(listener)
    tree = parser.stlformula()
    visitor = Visitor()

    return visitor.visit(tree)  # type: ignore
