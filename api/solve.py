import hmac
import json
import logging
import os
import time

from ortools.sat.python import cp_model

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

API_VERSION = 1
MAX_ENTRIES = 1_000
MAX_CANDIDATES = 30_000
MAX_CANDIDATES_PER_ENTRY = 128
MAX_TEACHER_OPTIONS_PER_ENTRY = 128
TEACHER_REASSIGNMENT_PENALTY = 100_000_000
MAX_SECTION_CONFLICT_GROUPS = 64
MAX_SECTION_CONFLICT_GROUP_ID_LENGTH = 512
MAX_REQUEST_BYTES = 4 * 1024 * 1024
MAX_SOLVE_SECONDS = 1 * 60
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")


class RequestError(ValueError):
    pass


def _validate_request(payload):
    if not isinstance(payload, dict) or payload.get("version") != API_VERSION:
        raise RequestError("Unsupported request version.")
    if "optimizeTeacherAssignments" in payload and not isinstance(
        payload["optimizeTeacherAssignments"], bool
    ):
        raise RequestError("Invalid optimizeTeacherAssignments.")

    entries = payload.get("entries")
    if not isinstance(entries, list) or not entries or len(entries) > MAX_ENTRIES:
        raise RequestError("Invalid number of schedule entries.")

    seen_ids = set()
    candidate_count = 0
    teacher_options_by_offering = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise RequestError("Invalid schedule entry.")

        entry_id = entry.get("id")
        if (
            not isinstance(entry_id, str)
            or not entry_id
            or len(entry_id) > 256
            or entry_id in seen_ids
        ):
            raise RequestError("Schedule entry IDs must be unique non-empty strings.")
        seen_ids.add(entry_id)

        for field in ("sectionCode", "subjectId"):
            value = entry.get(field)
            if not isinstance(value, str) or not value or len(value) > 128:
                raise RequestError(f"Invalid {field}.")

        section_conflict_groups = entry.get("sectionConflictGroups", [])
        if (
            not isinstance(section_conflict_groups, list)
            or len(section_conflict_groups) > MAX_SECTION_CONFLICT_GROUPS
            or any(
                not isinstance(group_id, str)
                or not group_id
                or len(group_id) > MAX_SECTION_CONFLICT_GROUP_ID_LENGTH
                for group_id in section_conflict_groups
            )
            or len(set(section_conflict_groups)) != len(section_conflict_groups)
        ):
            raise RequestError("Invalid sectionConflictGroups.")

        teacher_id = entry.get("teacherId")
        if teacher_id is not None and (
            not isinstance(teacher_id, str) or not teacher_id or len(teacher_id) > 128
        ):
            raise RequestError("Invalid teacherId.")

        teacher_options = entry.get("teacherOptions")
        if teacher_options is not None and (
            not isinstance(teacher_options, list)
            or not teacher_options
            or len(teacher_options) > MAX_TEACHER_OPTIONS_PER_ENTRY
            or any(
                not isinstance(option, str) or not option or len(option) > 128
                for option in teacher_options
            )
            or len(set(teacher_options)) != len(teacher_options)
            or teacher_id not in teacher_options
        ):
            raise RequestError("Invalid teacherOptions.")

        offering_key = (entry["sectionCode"], entry["subjectId"])
        offering_teachers = (teacher_id, tuple(teacher_options or ()))
        existing_offering_teachers = teacher_options_by_offering.get(offering_key)
        if (
            existing_offering_teachers is not None
            and existing_offering_teachers != offering_teachers
        ):
            raise RequestError(
                "A section subject offering must use consistent teacher options."
            )
        teacher_options_by_offering[offering_key] = offering_teachers

        duration = entry.get("durationMinutes")
        if (
            not isinstance(duration, int)
            or isinstance(duration, bool)
            or duration < 30
            or duration > 240
            or duration % 30 != 0
        ):
            raise RequestError("Invalid durationMinutes.")

        candidates = entry.get("candidates")
        if (
            not isinstance(candidates, list)
            or not candidates
            or len(candidates) > MAX_CANDIDATES_PER_ENTRY
        ):
            raise RequestError("Each schedule entry must have valid placement candidates.")

        seen_candidates = set()
        for candidate in candidates:
            if not isinstance(candidate, dict):
                raise RequestError("Invalid placement candidate.")
            day = candidate.get("day")
            start_minute = candidate.get("startMinute")
            room_id = candidate.get("roomId")
            room_name = candidate.get("roomName")
            penalty = candidate.get("penalty")
            if (
                day not in DAYS
                or not isinstance(start_minute, int)
                or isinstance(start_minute, bool)
                or start_minute < 7 * 60
                or start_minute + duration > 22 * 60
                or start_minute % 30 != 0
                or (
                    room_id is not None
                    and (not isinstance(room_id, str) or not room_id or len(room_id) > 128)
                )
                or not isinstance(room_name, str)
                or len(room_name) > 256
                or not isinstance(penalty, int)
                or isinstance(penalty, bool)
                or penalty < 0
                or penalty > 1_000_000
            ):
                raise RequestError("Invalid placement candidate fields.")

            candidate_key = (day, start_minute, room_id)
            if candidate_key in seen_candidates:
                raise RequestError("Duplicate placement candidate.")
            seen_candidates.add(candidate_key)

            teacher_penalties = candidate.get("teacherPenalties")
            allowed_teacher_ids = {
                candidate_teacher_id
                for candidate_teacher_id in (teacher_options or [teacher_id])
                if candidate_teacher_id
            }
            eligible_teacher_ids = candidate.get("eligibleTeacherIds")
            if eligible_teacher_ids is not None and (
                not isinstance(eligible_teacher_ids, list)
                or any(
                    not isinstance(candidate_teacher_id, str)
                    or candidate_teacher_id not in allowed_teacher_ids
                    for candidate_teacher_id in eligible_teacher_ids
                )
                or len(set(eligible_teacher_ids)) != len(eligible_teacher_ids)
            ):
                raise RequestError("Invalid candidate eligibleTeacherIds.")
            if teacher_penalties is not None and (
                not isinstance(teacher_penalties, dict)
                or set(teacher_penalties) != allowed_teacher_ids
                or any(
                    not isinstance(candidate_teacher_id, str)
                    or candidate_teacher_id not in allowed_teacher_ids
                    or not isinstance(penalty, int)
                    or isinstance(penalty, bool)
                    or penalty < 0
                    or penalty > 1_000_000
                    for candidate_teacher_id, penalty in teacher_penalties.items()
                )
            ):
                raise RequestError("Invalid candidate teacherPenalties.")

        candidate_count += len(candidates) * len(teacher_options or [teacher_id])
    if candidate_count > MAX_CANDIDATES:
        raise RequestError("The request exceeds the candidate limit.")

    _validate_teacher_availability(payload, entries)
    return entries


def _validate_teacher_availability(payload, entries):
    availability = payload.get("teacherAvailability", {})
    if not isinstance(availability, dict):
        raise RequestError("Invalid teacherAvailability.")

    teacher_ids = {
        teacher_id
        for entry in entries
        for teacher_id in [entry["teacherId"], *entry.get("teacherOptions", [])]
        if teacher_id
    }
    if teacher_ids != set(availability):
        raise RequestError("Teacher availability must be provided for every assigned teacher.")

    for teacher_id, windows in availability.items():
        if (
            not isinstance(teacher_id, str)
            or not teacher_id
            or not isinstance(windows, list)
            or not windows
            or len(windows) > 64
        ):
            raise RequestError("Invalid teacher availability windows.")

        for window in windows:
            if not isinstance(window, dict):
                raise RequestError("Invalid teacher availability window.")
            days = window.get("days")
            start_minute = window.get("startMinutes")
            end_minute = window.get("endMinutes")
            if (
                not isinstance(days, list)
                or not days
                or len(days) > len(DAYS)
                or any(not isinstance(day, str) or day not in DAYS for day in days)
                or len(set(days)) != len(days)
                or not isinstance(start_minute, int)
                or isinstance(start_minute, bool)
                or start_minute < 0
                or start_minute >= 24 * 60
                or not isinstance(end_minute, int)
                or isinstance(end_minute, bool)
                or end_minute <= start_minute
                or end_minute > 24 * 60
            ):
                raise RequestError("Invalid teacher availability window fields.")

    return availability


def _validate_room_type_by_room_id(payload):
    room_types = payload.get("roomTypeByRoomId", {})
    if not isinstance(room_types, dict):
        raise RequestError("Invalid roomTypeByRoomId.")

    for room_id, room_type in room_types.items():
        if (
            not isinstance(room_id, str)
            or not room_id
            or len(room_id) > 128
            or not isinstance(room_type, dict)
        ):
            raise RequestError("Invalid room type metadata.")
        room_type_id = room_type.get("roomTypeId")
        room_type_name = room_type.get("roomTypeName")
        if (
            not isinstance(room_type_id, str)
            or not room_type_id
            or len(room_type_id) > 128
            or not isinstance(room_type_name, str)
            or not room_type_name
            or len(room_type_name) > 256
        ):
            raise RequestError("Invalid room type metadata fields.")

    return room_types


def _build_diagnosis_context(entries, teacher_availability, room_type_by_room_id):
    room_ids = {
        candidate["roomId"]
        for entry in entries
        for candidate in entry["candidates"]
        if candidate["roomId"]
    }
    return {
        "version": 1,
        "entries": [
            {
                "id": entry["id"],
                "sectionCode": entry["sectionCode"],
                "subjectId": entry["subjectId"],
                "teacherId": entry["teacherId"],
                **(
                    {"teacherOptions": entry["teacherOptions"]}
                    if entry.get("teacherOptions") is not None
                    else {}
                ),
                "durationMinutes": entry["durationMinutes"],
                "sectionConflictGroups": entry.get("sectionConflictGroups", []),
                "candidates": [
                    {
                        "day": candidate["day"],
                        "startMinute": candidate["startMinute"],
                        "roomId": candidate["roomId"],
                        **(
                            {"eligibleTeacherIds": candidate["eligibleTeacherIds"]}
                            if candidate.get("eligibleTeacherIds") is not None
                            else {}
                        ),
                    }
                    for candidate in entry["candidates"]
                ],
            }
            for entry in entries
        ],
        "teacherAvailability": teacher_availability,
        "roomTypeByRoomId": {
            room_id: room_type_by_room_id[room_id]
            for room_id in room_ids
            if room_id in room_type_by_room_id
        },
    }


def _candidate_is_within_availability(availability_windows, candidate, duration):
    start_minute = candidate["startMinute"]
    end_minute = start_minute + duration
    return any(
        candidate["day"] in window["days"]
        and start_minute >= window["startMinutes"]
        and end_minute <= window["endMinutes"]
        for window in availability_windows
    )


def _resource_group_summary(resource_groups):
    group_sizes = [len(intervals) for intervals in resource_groups.values()]
    return {
        "groups": len(group_sizes),
        "candidateIntervals": sum(group_sizes),
        "largestGroup": max(group_sizes, default=0),
    }


def _solve(payload):
    entries = _validate_request(payload)
    teacher_availability = _validate_teacher_availability(payload, entries)
    room_type_by_room_id = _validate_room_type_by_room_id(payload)
    optimize_teacher_assignments = payload.get("optimizeTeacherAssignments", False)
    candidate_count = sum(
        len(entry["candidates"])
        * len(entry.get("teacherOptions") or [entry["teacherId"]])
        for entry in entries
    )
    logger.info(
        "CP-SAT solve started: entries=%d candidates=%d max_time_seconds=%d",
        len(entries),
        candidate_count,
        MAX_SOLVE_SECONDS,
    )
    model = cp_model.CpModel()
    intervals_by_section = {}
    intervals_by_section_conflict_group = {}
    intervals_by_teacher = {}
    intervals_by_room = {}
    candidate_literals = {}
    teacher_choice_literals = {}
    objective_terms = []
    availability_filtered_candidate_count = 0
    entry_candidate_diagnostics = []

    offering_groups = {}
    for entry in entries:
        offering_key = (entry["sectionCode"], entry["subjectId"])
        offering_group = offering_groups.setdefault(
            offering_key,
            {
                "teacherId": entry["teacherId"],
                "teacherOptions": entry.get("teacherOptions"),
            },
        )

    for offering_key, offering_group in offering_groups.items():
        teacher_options = offering_group["teacherOptions"]
        if not teacher_options:
            continue
        choices = {
            teacher_id: model.new_bool_var(
                f"offering_{len(teacher_choice_literals)}_teacher_{teacher_index}"
            )
            for teacher_index, teacher_id in enumerate(teacher_options)
        }
        model.add_exactly_one(list(choices.values()))
        for teacher_id, literal in choices.items():
            if teacher_id != offering_group["teacherId"]:
                objective_terms.append(
                    (
                        1
                        if optimize_teacher_assignments
                        else TEACHER_REASSIGNMENT_PENALTY
                    )
                    * literal
                )
        teacher_choice_literals[offering_key] = choices

    flexible_groups_by_subject = {}
    for offering_key, offering_group in offering_groups.items():
        if offering_group["teacherOptions"]:
            flexible_groups_by_subject.setdefault(offering_key[1], []).append(
                offering_key
            )

    for subject_id, flexible_offering_keys in flexible_groups_by_subject.items():
        subject_offering_keys = [
            offering_key
            for offering_key in offering_groups
            if offering_key[1] == subject_id
        ]
        original_teacher_counts = {}
        fixed_teacher_counts = {}
        for offering_key in subject_offering_keys:
            offering_group = offering_groups[offering_key]
            teacher_id = offering_group["teacherId"]
            if not teacher_id:
                continue
            original_teacher_counts[teacher_id] = (
                original_teacher_counts.get(teacher_id, 0) + 1
            )
            if not offering_group["teacherOptions"]:
                fixed_teacher_counts[teacher_id] = (
                    fixed_teacher_counts.get(teacher_id, 0) + 1
                )

        subject_teacher_ids = set(original_teacher_counts)
        for offering_key in flexible_offering_keys:
            subject_teacher_ids.update(
                teacher_choice_literals[offering_key]
            )
        for teacher_id in subject_teacher_ids:
            flexible_assignments = [
                teacher_choice_literals[offering_key][teacher_id]
                for offering_key in flexible_offering_keys
                if teacher_id in teacher_choice_literals[offering_key]
            ]
            required_count = original_teacher_counts.get(
                teacher_id, 0
            ) - fixed_teacher_counts.get(teacher_id, 0)
            if flexible_assignments:
                model.add(sum(flexible_assignments) == required_count)
            elif required_count:
                model.add(False)

    for entry_index, entry in enumerate(entries):
        literals = []
        available_candidate_count = 0
        duration = entry["durationMinutes"]
        offering_key = (entry["sectionCode"], entry["subjectId"])
        candidate_teacher_ids = entry.get("teacherOptions") or [entry["teacherId"]]
        for candidate_index, candidate in enumerate(entry["candidates"]):
            candidate_has_available_teacher = False
            for teacher_index, teacher_id in enumerate(candidate_teacher_ids):
                literal = model.new_bool_var(
                    f"e{entry_index}_c{candidate_index}_t{teacher_index}"
                )
                eligible_teacher_ids = candidate.get("eligibleTeacherIds")
                if (
                    eligible_teacher_ids is not None
                    and teacher_id not in eligible_teacher_ids
                ):
                    model.add(literal == 0)
                elif teacher_id and not _candidate_is_within_availability(
                    teacher_availability[teacher_id], candidate, duration
                ):
                    model.add(literal == 0)
                    availability_filtered_candidate_count += 1
                else:
                    candidate_has_available_teacher = True
                absolute_start = (
                    DAYS.index(candidate["day"]) * 24 * 60
                    + candidate["startMinute"]
                )
                interval = model.new_optional_fixed_size_interval_var(
                    absolute_start,
                    duration,
                    literal,
                    f"i{entry_index}_c{candidate_index}_t{teacher_index}",
                )
                intervals_by_section.setdefault(entry["sectionCode"], []).append(
                    interval
                )
                for group_id in entry.get("sectionConflictGroups", []):
                    intervals_by_section_conflict_group.setdefault(
                        group_id, []
                    ).append(interval)
                if teacher_id:
                    intervals_by_teacher.setdefault(teacher_id, []).append(interval)
                if candidate["roomId"]:
                    intervals_by_room.setdefault(candidate["roomId"], []).append(
                        interval
                    )
                if entry.get("teacherOptions"):
                    model.add(
                        literal <= teacher_choice_literals[offering_key][teacher_id]
                    )
                literals.append(literal)
                candidate_penalty = candidate["penalty"] + candidate.get(
                    "teacherPenalties", {}
                ).get(teacher_id, 0)
                objective_terms.append(candidate_penalty * literal)
                candidate_literals[(entry_index, candidate_index, teacher_id)] = (
                    literal
                )
            if candidate_has_available_teacher:
                available_candidate_count += 1
        model.add_exactly_one(literals)
        entry_candidate_diagnostics.append(
            {
                "id": entry["id"],
                "sectionCode": entry["sectionCode"],
                "subjectId": entry["subjectId"],
                "teacherId": entry["teacherId"],
                "durationMinutes": duration,
                "sectionConflictGroups": entry.get("sectionConflictGroups", []),
                "candidateCount": len(entry["candidates"]),
                "availableCandidates": available_candidate_count,
            }
        )

    for resource_intervals in (
        *intervals_by_section.values(),
        *intervals_by_section_conflict_group.values(),
        *intervals_by_teacher.values(),
        *intervals_by_room.values(),
    ):
        model.add_no_overlap(resource_intervals)

    model.minimize(sum(objective_terms))
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = MAX_SOLVE_SECONDS
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = 17
    solve_started = time.monotonic()
    status = solver.solve(model)
    elapsed_seconds = time.monotonic() - solve_started
    status_name = solver.status_name(status)
    logger.info(
        "CP-SAT solve finished: status=%s elapsed_seconds=%.3f branches=%d conflicts=%d",
        status_name,
        elapsed_seconds,
        solver.num_branches,
        solver.num_conflicts,
    )
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        logger.warning("CP-SAT solve returned no schedule: status=%s", status_name)
        zero_candidate_entries = [
            item for item in entry_candidate_diagnostics if item["availableCandidates"] == 0
        ]
        most_constrained_entries = sorted(
            entry_candidate_diagnostics,
            key=lambda item: item["availableCandidates"],
        )[:10]
        diagnostics = {
            "entries": len(entries),
            "candidates": candidate_count,
            "availabilityFilteredCandidates": availability_filtered_candidate_count,
            "zeroEligibleEntryCount": len(zero_candidate_entries),
            "zeroEligibleEntries": zero_candidate_entries[:10],
            "mostConstrainedEntries": most_constrained_entries,
            "resourceGroups": {
                "sections": _resource_group_summary(intervals_by_section),
                "teachers": _resource_group_summary(intervals_by_teacher),
                "rooms": _resource_group_summary(intervals_by_room),
            },
        }
        logger.warning(
            "CP-SAT solve diagnostics: %s",
            json.dumps(diagnostics, separators=(",", ":")),
        )
        logger.warning("CP-SAT response stats:\n%s", solver.response_stats())
        return 409, {
            "version": API_VERSION,
            "status": status_name,
            "assignments": [],
            **(
                {
                    "diagnosisContext": _build_diagnosis_context(
                        entries,
                        teacher_availability,
                        room_type_by_room_id,
                    )
                }
                if status == cp_model.INFEASIBLE
                else {}
            ),
            "entryDiagnostics": {
                "entries": entry_candidate_diagnostics,
                "zeroAvailableEntries": zero_candidate_entries,
                "mostConstrainedEntries": most_constrained_entries,
                "availabilityFilteredCandidates": availability_filtered_candidate_count,
            },
        }

    assignments = []
    for entry_index, entry in enumerate(entries):
        for candidate_index, candidate in enumerate(entry["candidates"]):
            candidate_teacher_ids = entry.get("teacherOptions") or [entry["teacherId"]]
            for teacher_id in candidate_teacher_ids:
                if solver.value(
                    candidate_literals[(entry_index, candidate_index, teacher_id)]
                ):
                    assignments.append(
                        {"id": entry["id"], "teacherId": teacher_id, **candidate}
                    )
                    break
            else:
                continue
            break

    return 200, {
        "version": API_VERSION,
        "status": status_name,
        "assignments": assignments,
        "objective": solver.objective_value,
    }


def _diagnose(payload):
    from api.infeasibility_diagnosis import diagnose_infeasibility

    if not isinstance(payload, dict) or payload.get("version") != API_VERSION:
        raise RequestError("Unsupported diagnosis request version.")

    context = payload.get("diagnosisContext")
    if (
        not isinstance(context, dict)
        or not isinstance(context.get("version"), int)
        or isinstance(context.get("version"), bool)
        or context["version"] != 1
    ):
        raise RequestError("Invalid diagnosisContext version.")

    context_entries = context.get("entries")
    if not isinstance(context_entries, list) or not context_entries:
        raise RequestError("Invalid diagnosisContext entries.")
    entries_for_validation = []
    for entry in context_entries:
        if not isinstance(entry, dict):
            raise RequestError("Invalid diagnosisContext entry.")
        candidates = entry.get("candidates")
        if not isinstance(candidates, list):
            raise RequestError("Invalid diagnosisContext candidates.")
        candidates_for_validation = []
        for candidate in candidates:
            if not isinstance(candidate, dict) or "roomId" not in candidate:
                raise RequestError("Invalid diagnosisContext candidate.")
            candidates_for_validation.append(
                {
                    "day": candidate.get("day"),
                    "startMinute": candidate.get("startMinute"),
                    "roomId": candidate["roomId"],
                    "roomName": "",
                    "penalty": 0,
                    **(
                        {"eligibleTeacherIds": candidate["eligibleTeacherIds"]}
                        if candidate.get("eligibleTeacherIds") is not None
                        else {}
                    ),
                }
            )
        entries_for_validation.append(
            {
                "id": entry.get("id"),
                "sectionCode": entry.get("sectionCode"),
                "subjectId": entry.get("subjectId"),
                "teacherId": entry.get("teacherId"),
                **(
                    {"teacherOptions": entry["teacherOptions"]}
                    if entry.get("teacherOptions") is not None
                    else {}
                ),
                "durationMinutes": entry.get("durationMinutes"),
                "sectionConflictGroups": entry.get("sectionConflictGroups", []),
                "candidates": candidates_for_validation,
            }
        )

    diagnosis_payload = {
        "version": API_VERSION,
        "entries": entries_for_validation,
        "teacherAvailability": context.get("teacherAvailability"),
    }
    entries = _validate_request(diagnosis_payload)
    teacher_availability = _validate_teacher_availability(diagnosis_payload, entries)
    room_type_by_room_id = _validate_room_type_by_room_id(
        {"roomTypeByRoomId": context.get("roomTypeByRoomId")}
    )
    recommendations = diagnose_infeasibility(
        entries,
        teacher_availability,
        room_type_by_room_id,
    )
    return 200, {
        "version": API_VERSION,
        "recommendations": recommendations,
    }


def _respond(start_response, status, payload, extra_headers=()):
    body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    status_text = {
        200: "200 OK",
        400: "400 Bad Request",
        401: "401 Unauthorized",
        405: "405 Method Not Allowed",
        409: "409 Conflict",
        411: "411 Length Required",
        413: "413 Payload Too Large",
        503: "503 Service Unavailable",
    }[status]
    headers = [
        ("Content-Type", "application/json; charset=utf-8"),
        ("Content-Length", str(len(body))),
        ("Cache-Control", "no-store"),
        *extra_headers,
    ]
    start_response(status_text, headers)
    return [body]


def app(environ, start_response):
    method = environ.get("REQUEST_METHOD", "")
    if method == "GET":
        return _respond(
            start_response,
            200,
            {"service": "cp-sat-scheduler", "status": "ready", "version": API_VERSION},
        )
    if method != "POST":
        return _respond(
            start_response,
            405,
            {"error": "Method not allowed."},
            (("Allow", "GET, POST"),),
        )

    expected_token = os.environ.get("CP_SAT_API_TOKEN", "")
    if not expected_token:
        return _respond(start_response, 503, {"error": "Solver authentication is not configured."})
    authorization = environ.get("HTTP_AUTHORIZATION", "")
    if not authorization.startswith("Bearer "):
        return _respond(start_response, 401, {"error": "Unauthorized."})
    supplied_token = authorization.removeprefix("Bearer ")
    if not hmac.compare_digest(supplied_token, expected_token):
        return _respond(start_response, 401, {"error": "Unauthorized."})

    try:
        content_length = int(environ.get("CONTENT_LENGTH", ""))
    except (TypeError, ValueError):
        return _respond(start_response, 411, {"error": "Content-Length is required."})
    if content_length <= 0:
        return _respond(start_response, 400, {"error": "Request body is required."})
    if content_length > MAX_REQUEST_BYTES:
        return _respond(start_response, 413, {"error": "Request body is too large."})

    try:
        raw_body = environ["wsgi.input"].read(content_length)
        payload = json.loads(raw_body)
        path = environ.get("PATH_INFO", "").rstrip("/")
        if path.rsplit("/", 1)[-1] == "diagnose":
            status, response = _diagnose(payload)
        else:
            status, response = _solve(payload)
        return _respond(start_response, status, response)
    except (UnicodeDecodeError, json.JSONDecodeError, RequestError) as error:
        logger.warning("Invalid CP-SAT request: %s", error)
        return _respond(start_response, 400, {"error": str(error)})
    except Exception:
        logger.exception("CP-SAT request failed unexpectedly")
        return _respond(start_response, 503, {"error": "CP-SAT could not complete the request."})