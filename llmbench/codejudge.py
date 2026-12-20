"""Interpreter for the small Python subset used by the programming fixtures.

Model output is parsed into a syntax tree. The grader interprets approved nodes
and operates only on fixture values, with fixed step and size budgets.
"""
import ast
import copy
import io
import operator
import re
import tokenize


class Unsupported(ValueError):
    pass


class Limit(ValueError):
    pass


class Returned(Exception):
    pass


MATH = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod}
COMPARE = {ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
           ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
           ast.Is: operator.is_, ast.IsNot: operator.is_not, ast.In: lambda a, b: a in b,
           ast.NotIn: lambda a, b: a not in b}
CALLS = {"len": len, "min": min, "max": max, "sum": sum, "abs": abs, "enumerate": enumerate,
         "sorted": sorted, "range": range, "list": list, "reversed": reversed, "bool": bool}
METHODS = {list: {"append", "pop", "index", "copy", "extend", "sort"},
           str: {"lower", "casefold", "strip"}, dict: {"get"}}


def exact(actual, expected):
    if type(actual) is not type(expected):
        return False
    if isinstance(expected, (list, tuple)):
        return len(actual) == len(expected) and all(exact(a, b) for a, b in zip(actual, expected))
    if isinstance(expected, dict):
        return actual.keys() == expected.keys() and all(exact(actual[key], val) for key, val in expected.items())
    return actual == expected


def fenced_blocks(output):
    return re.findall(r"```(?:python|py)?[ \t]*\n(.*?)```", output, re.I | re.S)


def answer_code(output):
    blocks = fenced_blocks(output)
    if len(blocks) > 1:
        raise Unsupported("multiple code blocks")
    inline = re.fullmatch(r"`([^`\n]+)`", output.strip())
    return (blocks[0] if blocks else inline[1] if inline else output).strip()


def comments(code):
    found = set()
    try:
        for token in tokenize.generate_tokens(io.StringIO(code).readline):
            if token.type == tokenize.COMMENT:
                found.add(token.start[0])
    except (tokenize.TokenError, SyntaxError):
        return None
    return {"comments": len(found), "nonblank_lines": sum(bool(line.strip()) for line in code.splitlines())}


class Interpreter:
    def __init__(self, names, step_limit, banned=()):
        self.names = copy.deepcopy(names)
        self.steps = step_limit
        self.banned = set(banned)

    def tick(self):
        self.steps -= 1
        if self.steps < 0:
            raise Limit("step limit exceeded")

    def get(self, node):
        self.tick()
        result = self.evaluate(node)
        if isinstance(result, int) and result.bit_length() > 40:
            raise Limit("integer size limit exceeded")
        if isinstance(result, (str, list, range, tuple, dict)) and len(result) > 8192:
            raise Limit("sequence size limit exceeded")
        return result

    def assign(self, node, value):
        if isinstance(node, ast.Name):
            self.names[node.id] = value
        elif isinstance(node, ast.Tuple) and isinstance(value, (tuple, list)) and len(node.elts) == len(value):
            for target, part in zip(node.elts, value):
                self.assign(target, part)
        elif isinstance(node, ast.Subscript):
            container = self.get(node.value)
            index = self.get(node.slice)
            if type(container) is not list or type(index) is not int:
                raise Unsupported("assignment must target a list index")
            container[index] = value
        else:
            raise Unsupported("unsupported assignment target")

    def binary(self, operation, left, right):
        operator_type = type(operation)
        if operator_type is ast.Pow:
            if type(left) is not int or type(right) is not int or right < 0:
                raise Unsupported("powers require integers and a nonnegative exponent")
            if right > 40:
                raise Limit("exponent size limit exceeded")
            return pow(left, right)
        if operator_type not in MATH:
            raise Unsupported("unsupported arithmetic")
        if operator_type is ast.Mult:
            if isinstance(left, (list, tuple, str)) and isinstance(right, int) and len(left) * right > 8192:
                raise Limit("sequence size limit exceeded")
            if isinstance(right, (list, tuple, str)) and isinstance(left, int) and len(right) * left > 8192:
                raise Limit("sequence size limit exceeded")
        return MATH[operator_type](left, right)

    def evaluate(self, node):
        if isinstance(node, ast.Constant) and type(node.value) in {int, str, bool, type(None)}:
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in self.names:
                raise Unsupported(f"unknown variable {node.id}")
            return self.names[node.id]
        if isinstance(node, (ast.List, ast.Tuple)):
            values = [self.get(item) for item in node.elts]
            return values if isinstance(node, ast.List) else tuple(values)
        if isinstance(node, ast.Dict) and all(key is not None for key in node.keys):
            return {self.get(key): self.get(value) for key, value in zip(node.keys, node.values)}
        if isinstance(node, ast.Subscript):
            return self.get(node.value)[self.get(node.slice)]
        if isinstance(node, ast.Slice):
            return slice(*(self.get(part) if part else None for part in (node.lower, node.upper, node.step)))
        if isinstance(node, ast.BinOp):
            return self.binary(node.op, self.get(node.left), self.get(node.right))
        if isinstance(node, ast.UnaryOp):
            value = self.get(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            if isinstance(node.op, ast.USub):
                return -value
        if isinstance(node, ast.BoolOp):
            for item in node.values:
                value = self.get(item)
                if bool(value) == isinstance(node.op, ast.Or):
                    return value
            return value
        if isinstance(node, ast.Compare):
            left = self.get(node.left)
            for op, comparator in zip(node.ops, node.comparators):
                right = self.get(comparator)
                if type(op) not in COMPARE:
                    raise Unsupported("unsupported comparison")
                if not COMPARE[type(op)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.IfExp):
            return self.get(node.body if self.get(node.test) else node.orelse)
        if isinstance(node, (ast.ListComp, ast.GeneratorExp)):
            if len(node.generators) != 1 or node.generators[0].is_async:
                raise Unsupported("only one synchronous comprehension loop is supported")
            generator = node.generators[0]
            values = []
            original = self.names.copy()
            try:
                for value in self.get(generator.iter):
                    self.tick()
                    self.assign(generator.target, value)
                    if all(self.get(test) for test in generator.ifs):
                        values.append(self.get(node.elt))
            finally:
                self.names = original
            return values
        if isinstance(node, ast.Call):
            return self.call(node)
        raise Unsupported(f"unsupported syntax: {type(node).__name__}")

    def call(self, node):
        args = [self.get(value) for value in node.args]
        function = node.func
        if isinstance(function, ast.Name):
            name = function.id
            if name in self.banned or name not in CALLS:
                raise Unsupported(f"call to {name} is unavailable")
            if node.keywords:
                if name != "sorted" or len(node.keywords) != 1:
                    raise Unsupported("unsupported call options")
                option = node.keywords[0]
                if option.arg == "reverse":
                    return sorted(*args, reverse=self.get(option.value))
                key = option.value
                if (option.arg == "key" and isinstance(key, ast.Attribute)
                        and isinstance(key.value, ast.Name) and key.value.id == "str"):
                    if key.attr in {"lower", "casefold"}:
                        return sorted(*args, key=getattr(str, key.attr))
                raise Unsupported("sorting key must be str.lower or str.casefold")
            value = CALLS[name](*args)
            return list(value) if name in {"enumerate", "reversed"} else value
        if isinstance(function, ast.Attribute) and not node.keywords:
            obj = self.get(function.value)
            name = function.attr
            if name in METHODS.get(type(obj), ()) and name not in self.banned:
                value = getattr(obj, name)(*args)
                if len(obj) > 8192:
                    raise Limit("sequence size limit exceeded")
                return value
        raise Unsupported("unsupported function or method")

    def block(self, statements):
        for node in statements:
            self.tick()
            if isinstance(node, ast.Return):
                raise Returned(self.get(node.value) if node.value is not None else None)
            if isinstance(node, ast.Assign):
                value = self.get(node.value)
                for target in node.targets:
                    self.assign(target, value)
            elif isinstance(node, ast.AugAssign):
                self.assign(node.target, self.binary(node.op, self.get(node.target), self.get(node.value)))
            elif isinstance(node, ast.Expr):
                self.get(node.value)
            elif isinstance(node, ast.If):
                self.block(node.body if self.get(node.test) else node.orelse)
            elif isinstance(node, ast.While) and not node.orelse:
                while self.get(node.test):
                    self.tick()
                    self.block(node.body)
            elif isinstance(node, ast.For) and not node.orelse:
                for value in self.get(node.iter):
                    self.tick()
                    self.assign(node.target, value)
                    self.block(node.body)
            elif isinstance(node, ast.Try):
                self.try_value_error(node)
            else:
                raise Unsupported(f"unsupported statement: {type(node).__name__}")

    def try_value_error(self, node):
        if len(node.handlers) != 1 or node.orelse or node.finalbody:
            raise Unsupported("only a single except ValueError clause is supported")
        handler = node.handlers[0]
        if (not isinstance(handler.type, ast.Name) or handler.type.id != "ValueError"
                or handler.name is not None or "ValueError" in self.names):
            raise Unsupported("only a single except ValueError clause is supported")
        try:
            self.block(node.body)
        except ValueError as exc:
            if type(exc) is not ValueError:
                raise
            self.block(handler.body)


def grading_tree(code, style, names):
    if len(code) > 16_384:
        raise Limit("answer size limit exceeded")
    if style == "expression":
        return ast.parse(code, mode="eval").body
    module = ast.parse(code)
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        raise Unsupported("expected one function named solve")
    function = module.body[0]
    signature = function.args
    if (function.name != "solve" or [p.arg for p in signature.args] != list(names)
        or signature.posonlyargs or signature.kwonlyargs or signature.vararg or signature.kwarg
        or signature.defaults or function.decorator_list):
        raise Unsupported("function signature does not match the prompt")
    return function.body


def grade(case, output):
    try:
        code = answer_code(output)
    except Unsupported as exc:
        return {"passed": False, "reason": str(exc), "code": None}
    counts = comments(code) if code else None
    try:
        tree = grading_tree(code, case["style"], case["tests"][0][0])
    except (SyntaxError, Unsupported, Limit, RecursionError) as exc:
        return {"passed": False, "reason": str(exc), "code": counts if "```" in output else None}
    outcomes = []
    for names, expected in case["tests"]:
        interpreter = Interpreter(names, case.get("steps", 5000), case.get("banned", ()))
        try:
            if case["style"] == "expression":
                value = interpreter.get(tree)
            else:
                value = None
                try:
                    interpreter.block(tree)
                except Returned as finished:
                    value = finished.args[0]
            unchanged = exact(interpreter.names.get("xs"), names["xs"]) if case.get("preserve") else True
            passed = exact(value, expected) and unchanged
            outcomes.append({"passed": passed, "reason": None if passed else "unexpected return value or mutation"})
        except (Unsupported, Limit, ArithmeticError, IndexError, KeyError, TypeError, ValueError, RecursionError) as exc:
            outcomes.append({"passed": False, "reason": str(exc)})
    passed = all(result["passed"] for result in outcomes)
    return {"passed": passed, "reason": next((row["reason"] for row in outcomes if not row["passed"]), None),
            "checks": outcomes, "code": counts}
