import json

from ortools.sat.python import cp_model


def app(environ, start_response):
    if environ.get("REQUEST_METHOD") != "GET":
        body = json.dumps({"error": "Method not allowed"}).encode("utf-8")
        start_response(
            "405 Method Not Allowed",
            [
                ("Content-Type", "application/json"),
                ("Content-Length", str(len(body))),
                ("Allow", "GET"),
            ],
        )
        return [body]

    model = cp_model.CpModel()
    x = model.new_int_var(0, 10, "x")
    y = model.new_int_var(0, 10, "y")
    model.add(x + y == 10)
    model.maximize(x + 2 * y)

    solver = cp_model.CpSolver()
    status = solver.solve(model)
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        body = json.dumps({"error": "CP-SAT did not find a solution"}).encode("utf-8")
        start_response(
            "500 Internal Server Error",
            [("Content-Type", "application/json"), ("Content-Length", str(len(body)))],
        )
        return [body]

    result = {
        "status": solver.status_name(status),
        "x": solver.value(x),
        "y": solver.value(y),
        "objective": solver.objective_value,
    }
    body = json.dumps(result).encode("utf-8")
    start_response(
        "200 OK",
        [("Content-Type", "application/json"), ("Content-Length", str(len(body)))],
    )
    return [body]