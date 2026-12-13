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
MAX_ROOMS = 512
MAX_EXPANDED_CANDIDATES = 300_000
MAX_TEACHER_OPTIONS_PER_ENTRY = 128
TEACHER_REASSIGNMENT_PENALTY = 100_000_000
MAX_SECTION_CONFLICT_GROUPS = 64
MAX_SECTION_CONFLICT_GROUP_ID_LENGTH = 512
MAX_REQUEST_BYTES = 10 * 1024 * 1024
MAX_SOLVE_SECONDS = 1 * 60
PHASE_SOLVE_SECONDS = {0: 60, 1: 90, 2: 4 * 60, 3: 4 * 60}
PHASE_ONE_SEED_REPAIR_SECONDS = 10
PHASE_ONE_SEED_REPAIR_MAX_ROUNDS = 5
PHASE_ONE_SEED_REPAIR_ROUND_SECONDS = 3
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
WEEKDAYS = DAYS[:5]
TEACHER_EMPLOYMENT_CATEGORIES = {
    "full_time",
    "part_time_full_load",
    "part_time",
}


class RequestError(ValueError):
    pass


class _FeasibleSolutionSnapshot(cp_model.CpSolverSolutionCallback):
    def __init__(
            self,
            candidate_literals,
            room_choice_literals,
            has_objective=True,
            entries=None,
            room_pool=None,
            stop_on_first_valid=False,
            phase=0,
    ):
        super().__init__()
        self.candidate_literals = candidate_literals
        self.room_choice_literals = room_choice_literals
        self.has_objective = has_objective
        self.entries = entries
        self.room_pool = room_pool
        self.stop_on_first_valid = stop_on_first_valid
        self.phase = phase
        self.selected_candidates = ()
        self.selected_rooms = ()
        self.saved_objective = None
        self.solution_count = 0

    def on_solution_callback(self):
        selected_candidates = tuple(
            key
            for key, literal in self.candidate_literals.items()
            if self.boolean_value(literal)
        )
        selected_rooms = tuple(
            key
            for key, literal in self.room_choice_literals.items()
            if self.boolean_value(literal)
        )

        if self.stop_on_first_valid:
            rooms_by_id = {room["roomId"]: room for room in self.room_pool or []}
            selected_rooms_by_entry = dict(selected_rooms)
            assignments = []
            for entry_index, candidate_index, teacher_id in selected_candidates:
                if (
                        entry_index < 0
                        or entry_index >= len(self.entries)
                        or candidate_index < 0
                        or candidate_index >= len(self.entries[entry_index]["candidates"])
                ):
                    return
                entry = self.entries[entry_index]
                candidate = entry["candidates"][candidate_index]
                assignment = {
                    key: value
                    for key, value in candidate.items()
                    if key not in ("preferredRoomId", "isSeedPlacement")
                }
                assignment.update({"id": entry["id"], "teacherId": teacher_id})
                if self.room_pool is not None:
                    room = rooms_by_id.get(selected_rooms_by_entry.get(entry_index))
                    if room is None:
                        return
                    assignment["roomId"] = room["roomId"]
                    assignment["roomName"] = room["roomName"]
                assignments.append(assignment)

            if len(assignments) != len(self.entries):
                return
            issues = _validate_solution_assignments(
                self.entries, assignments, self.room_pool, self.phase
            )
            if any(issues.values()):
                return

        self.selected_candidates = selected_candidates
        self.selected_rooms = selected_rooms
        self.saved_objective = self.objective_value if self.has_objective else None
        self.solution_count += 1
        if self.stop_on_first_valid:
            self.stop_search()


def _validate_solution_assignments(entries, assignments, room_pool, phase=0):
    issues = {
        "incompleteEntries": [],
        "invalidAssignments": [],
        "sectionConflicts": [],
        "teacherConflicts": [],
        "roomConflicts": [],
    }
    if phase == 3:
        issues["shsWindowViolations"] = []
    entries_by_id = {entry["id"]: entry for entry in entries}
    if len(assignments) != len(entries):
        issues["incompleteEntries"].append(
            f"Expected {len(entries)} assignments but got {len(assignments)}."
        )

    rooms_by_id = {room["roomId"]: room for room in room_pool or []}
    selected_entries = []
    seen_ids = set()
    for assignment in assignments:
        entry = entries_by_id.get(assignment.get("id"))
        if entry is None or assignment["id"] in seen_ids:
            issues["invalidAssignments"].append(
                f"Unknown or duplicate assignment id: {assignment.get('id')}."
            )
            continue
        seen_ids.add(assignment["id"])

        teacher_id = assignment.get("teacherId")
        teacher_options = entry.get("teacherOptions") or [entry["teacherId"]]
        if teacher_id not in teacher_options:
            issues["invalidAssignments"].append(
                f"{entry['id']} was assigned an unapproved teacher."
            )

        candidates = [
            candidate
            for candidate in entry["candidates"]
            if candidate["day"] == assignment.get("day")
               and candidate["startMinute"] == assignment.get("startMinute")
               and (
                       room_pool is not None
                       or (
                               candidate["roomId"] == assignment.get("roomId")
                               and candidate["roomName"] == assignment.get("roomName")
                       )
               )
        ]
        if not candidates:
            issues["invalidAssignments"].append(
                f"{entry['id']} was assigned a placement not present in its candidates."
            )

        if phase == 3 and entry.get("isShs") and not _candidate_is_within_shs_window(
            assignment, entry["durationMinutes"]
        ):
            issues["shsWindowViolations"].append(
                f"{entry['id']} must be scheduled Monday-Friday between 07:00 and 18:00."
            )

        room_id = assignment.get("roomId")
        if room_pool is not None:
            selected_room = rooms_by_id.get(room_id)
            if (
                    selected_room is None
                    or selected_room["roomName"] != assignment.get("roomName")
                    or (
                    entry.get("requiredRoomTypeId") is not None
                    and selected_room.get("roomTypeId")
                    != entry["requiredRoomTypeId"]
            )
            ):
                issues["invalidAssignments"].append(
                    f"{entry['id']} was assigned an invalid or incompatible room."
                )
        elif room_id is not None and not any(
                candidate["roomId"] == room_id
                and candidate["roomName"] == assignment.get("roomName")
                for candidate in candidates
        ):
            issues["invalidAssignments"].append(
                f"{entry['id']} was assigned an unexpected room."
            )

        if not candidates:
            continue
        start = assignment["startMinute"]
        selected_entries.append(
            {
                "entry": entry,
                "day": assignment["day"],
                "start": start,
                "end": start + entry["durationMinutes"],
                "teacherId": teacher_id,
                "roomId": room_id,
            }
        )

    for entry in entries:
        if entry["id"] not in seen_ids:
            issues["incompleteEntries"].append(
                f"Missing assignment for {entry['id']}."
            )

    for first_index, first in enumerate(selected_entries):
        for second in selected_entries[first_index + 1 :]:
            if first["day"] != second["day"] or not (
                    first["start"] < second["end"]
                    and second["start"] < first["end"]
            ):
                continue

            first_entry = first["entry"]
            second_entry = second["entry"]
            conflict = f"{first_entry['id']} overlaps {second_entry['id']}."
            if (
                    first_entry["sectionCode"] == second_entry["sectionCode"]
                    or set(first_entry.get("sectionConflictGroups", []))
                    & set(second_entry.get("sectionConflictGroups", []))
            ):
                issues["sectionConflicts"].append(conflict)
            if first["teacherId"] and first["teacherId"] == second["teacherId"]:
                issues["teacherConflicts"].append(conflict)
            if first["roomId"] and first["roomId"] == second["roomId"]:
                issues["roomConflicts"].append(conflict)

    return issues


def _validate_room_pool(payload):
    if "rooms" not in payload:
        return None

    rooms = payload.get("rooms")
    if not isinstance(rooms, list) or not rooms or len(rooms) > MAX_ROOMS:
        raise RequestError("Invalid room inventory.")

    room_ids = set()
    for room in rooms:
        if not isinstance(room, dict):
            raise RequestError("Invalid room inventory entry.")
        room_id = room.get("roomId")
        room_name = room.get("roomName")
        room_type_id = room.get("roomTypeId")
        if (
                not isinstance(room_id, str)
                or not room_id
                or len(room_id) > 128
                or room_id in room_ids
                or not isinstance(room_name, str)
                or len(room_name) > 256
                or (
                room_type_id is not None
                and (
                        not isinstance(room_type_id, str)
                        or not room_type_id
                        or len(room_type_id) > 128
                )
        )
        ):
            raise RequestError("Invalid room inventory fields.")
        room_ids.add(room_id)

    return rooms


def _validate_request(payload):
    if not isinstance(payload, dict) or payload.get("version") != API_VERSION:
        raise RequestError("Unsupported request version.")
    room_pool = _validate_room_pool(payload)
    phase = payload.get("phase", 0)
    if not isinstance(phase, int) or isinstance(phase, bool) or phase not in (0, 1, 2, 3):
        raise RequestError("Invalid phase.")
    overlap_only = payload.get("overlapOnly", False)
    if not isinstance(overlap_only, bool):
        raise RequestError("Invalid overlapOnly.")
    if "optimizeTeacherAssignments" in payload and not isinstance(
            payload["optimizeTeacherAssignments"], bool
    ):
        raise RequestError("Invalid optimizeTeacherAssignments.")
    allow_section_teacher_swapping = payload.get(
        "allowSectionTeacherSwapping", False
    )
    if not isinstance(allow_section_teacher_swapping, bool):
        raise RequestError("Invalid allowSectionTeacherSwapping.")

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

        is_shs = entry.get("isShs", False)
        if not isinstance(is_shs, bool):
            raise RequestError("Invalid isShs.")

        required_room_type_id = entry.get("requiredRoomTypeId")
        if required_room_type_id is not None and (
                not isinstance(required_room_type_id, str)
                or not required_room_type_id
                or len(required_room_type_id) > 128
        ):
            raise RequestError("Invalid requiredRoomTypeId.")

        teacher_id = entry.get("teacherId")
        if teacher_id is not None and (
                not isinstance(teacher_id, str) or not teacher_id or len(teacher_id) > 128
        ):
            raise RequestError("Invalid teacherId.")

        teacher_options = entry.get("teacherOptions")
        if teacher_options is not None and not allow_section_teacher_swapping:
            raise RequestError("Teacher swapping is disabled.")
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
                    not overlap_only
                    and is_shs
                    and start_minute + duration > 18 * 60
            )
                    or (
                    room_id is not None
                    and (not isinstance(room_id, str) or not room_id or len(room_id) > 128)
            )
                    or (
                    room_pool is None
                    and overlap_only
                    and (not isinstance(room_id, str) or not room_id)
            )
                    or (room_pool is not None and room_id is not None)
                    or (
                    candidate.get("preferredRoomId") is not None
                    and (
                            not isinstance(candidate.get("preferredRoomId"), str)
                            or not candidate.get("preferredRoomId")
                            or len(candidate.get("preferredRoomId")) > 128
                    )
            )
                    or not isinstance(room_name, str)
                    or len(room_name) > 256
                    or not isinstance(penalty, int)
                    or isinstance(penalty, bool)
                    or penalty < 0
                    or penalty > 1_000_000
                    or (
                    "isSeedPlacement" in candidate
                    and not isinstance(candidate["isSeedPlacement"], bool)
            )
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
            preferred_teacher_id = candidate.get("preferredTeacherId")
            if eligible_teacher_ids is not None and (
                    not isinstance(eligible_teacher_ids, list)
                    or len(eligible_teacher_ids) > MAX_TEACHER_OPTIONS_PER_ENTRY
                    or any(
                not isinstance(candidate_teacher_id, str)
                or not candidate_teacher_id
                or len(candidate_teacher_id) > 128
                or (
                        teacher_id is not None
                        and candidate_teacher_id not in allowed_teacher_ids
                )
                for candidate_teacher_id in eligible_teacher_ids
            )
                    or len(set(eligible_teacher_ids)) != len(eligible_teacher_ids)
            ):
                raise RequestError("Invalid candidate eligibleTeacherIds.")
            if preferred_teacher_id is not None and (
                    not isinstance(preferred_teacher_id, str)
                    or not preferred_teacher_id
                    or len(preferred_teacher_id) > 128
                    or preferred_teacher_id not in allowed_teacher_ids
            ):
                raise RequestError("Invalid candidate preferredTeacherId.")
            if teacher_penalties is not None and (
                    not isinstance(teacher_penalties, dict)
                    or (
                            teacher_id is not None
                            and set(teacher_penalties) != allowed_teacher_ids
                    )
                    or any(
                not isinstance(candidate_teacher_id, str)
                or not candidate_teacher_id
                or len(candidate_teacher_id) > 128
                or (
                        teacher_id is not None
                        and candidate_teacher_id not in allowed_teacher_ids
                )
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

    if not overlap_only:
        _validate_teacher_availability(payload, entries)
        _validate_teacher_employment_categories(payload, entries)
    elif phase in (1, 2, 3):
        _validate_teacher_employment_categories(payload, entries)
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


def _validate_teacher_employment_categories(payload, entries):
    teacher_ids = {
        teacher_id
        for entry in entries
        for teacher_id in [entry["teacherId"], *entry.get("teacherOptions", [])]
        if teacher_id
    }
    categories = payload.get("teacherEmploymentCategories")
    if not teacher_ids and categories is None:
        return {}
    if not isinstance(categories, dict) or set(categories) != teacher_ids:
        raise RequestError(
            "Teacher employment categories must be provided for every assigned teacher."
        )
    if any(
            not isinstance(teacher_id, str)
            or not teacher_id
            or not isinstance(category, str)
            or category not in TEACHER_EMPLOYMENT_CATEGORIES
            for teacher_id, category in categories.items()
    ):
        raise RequestError("Invalid teacher employment category.")
    return categories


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


def _expand_room_pool_candidates(entries, room_pool):
    if room_pool is None:
        return entries

    expanded_entries = []
    for entry in entries:
        required_type_id = entry.get("requiredRoomTypeId")
        compatible_rooms = [
            room
            for room in room_pool
            if required_type_id is None or room.get("roomTypeId") == required_type_id
        ]
        expanded_candidates = []
        for candidate in entry["candidates"]:
            for room in compatible_rooms:
                expanded_candidate = {
                    **candidate,
                    "roomId": room["roomId"],
                    "roomName": room["roomName"],
                    "penalty": min(
                        1_000_000,
                        candidate["penalty"]
                        + (
                            0
                            if candidate.get("preferredRoomId") == room["roomId"]
                            else 5
                        ),
                        ),
                }
                expanded_candidate.pop("preferredRoomId", None)
                expanded_candidates.append(expanded_candidate)
        expanded_entries.append({**entry, "candidates": expanded_candidates})

    return expanded_entries


def _count_expanded_candidates(entries, room_pool):
    total = 0
    for entry in entries:
        compatible_room_count = 1
        if room_pool is not None:
            required_type_id = entry.get("requiredRoomTypeId")
            compatible_room_count = sum(
                1
                for room in room_pool
                if required_type_id is None
                or room.get("roomTypeId") == required_type_id
            )
        total += (
                len(entry["candidates"])
                * compatible_room_count
                * len(entry.get("teacherOptions") or [entry["teacherId"]])
        )
    return total


def _build_diagnosis_context(
        entries,
        teacher_availability,
        teacher_employment_categories,
        room_type_by_room_id,
        room_pool=None,
):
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
                "isShs": entry.get("isShs", False),
                **(
                    {"teacherOptions": entry["teacherOptions"]}
                    if entry.get("teacherOptions") is not None
                    else {}
                ),
                "durationMinutes": entry["durationMinutes"],
                "sectionConflictGroups": entry.get("sectionConflictGroups", []),
                **(
                    {"requiredRoomTypeId": entry["requiredRoomTypeId"]}
                    if entry.get("requiredRoomTypeId") is not None
                    else {}
                ),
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
        "teacherEmploymentCategories": teacher_employment_categories,
        "roomTypeByRoomId": {
            room_id: room_type_by_room_id[room_id]
            for room_id in (room_ids or set(room_type_by_room_id))
            if room_id in room_type_by_room_id
        },
        **({"rooms": room_pool} if room_pool is not None else {}),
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


def _candidate_is_within_teacher_constraints(
        teacher_id,
        teacher_availability,
        teacher_employment_categories,
        candidate,
        duration,
):
    if not _candidate_is_within_availability(
            teacher_availability[teacher_id], candidate, duration
    ):
        return False
    if teacher_employment_categories[teacher_id] != "full_time":
        return True
    start_minute = candidate["startMinute"]
    end_minute = start_minute + duration
    return (
            candidate["day"] in WEEKDAYS
            and start_minute >= 7 * 60
            and end_minute <= 18 * 60
    )


def _candidate_is_within_phase_constraints(
        phase,
        teacher_id,
        teacher_employment_categories,
        candidate,
        duration,
        is_shs=False,
):
    if phase == 3 and is_shs and not _candidate_is_within_shs_window(
        candidate, duration
    ):
        return False
    if (
            phase not in (1, 2, 3)
            or not teacher_id
            or teacher_employment_categories.get(teacher_id) != "full_time"
    ):
        return True
    start_minute = candidate["startMinute"]
    end_minute = start_minute + duration
    return (
            candidate["day"] in WEEKDAYS
            and start_minute >= 7 * 60
            and end_minute <= 18 * 60
    )


def _candidate_is_within_shs_window(candidate, duration):
    start_minute = candidate.get("startMinute")
    day = candidate.get("day")
    return (
        day in WEEKDAYS
        and isinstance(start_minute, int)
        and not isinstance(start_minute, bool)
        and start_minute >= 7 * 60
        and start_minute + duration <= 18 * 60
    )


def _resource_group_summary(resource_groups):
    group_sizes = [len(intervals) for intervals in resource_groups.values()]
    return {
        "groups": len(group_sizes),
        "candidateIntervals": sum(group_sizes),
        "largestGroup": max(group_sizes, default=0),
    }


def _capacity_precheck_group(label, members, capacity):
    if not members:
        return []

    if capacity <= 0:
        return [
            f"{label}: {len(members)} required meetings have no available resource capacity."
        ]

    issues = []
    reachable_cells = set()
    total_minutes = 0
    single_day_envelopes = {}

    for member in members:
        duration = member["durationMinutes"]
        candidates = member["candidates"]
        if not candidates:
            issues.append(
                f"{label}: required meeting {member['id']} has no usable candidate placements."
            )
            continue

        total_minutes += duration
        candidate_days = {candidate["day"] for candidate in candidates}
        if len(candidate_days) == 1:
            day = next(iter(candidate_days))
            starts = [candidate["startMinute"] for candidate in candidates]
            single_day_envelopes.setdefault(day, []).append(
                (min(starts), max(starts) + duration, duration)
            )

        for candidate in candidates:
            for minute in range(
                candidate["startMinute"],
                candidate["startMinute"] + duration,
                30,
            ):
                reachable_cells.add((candidate["day"], minute))

    reachable_minutes = capacity * len(reachable_cells) * 30
    if total_minutes > reachable_minutes:
        issues.append(
            f"{label}: CAPACITY SHORTFALL — {total_minutes} minutes are required, but the submitted candidates expose only {reachable_minutes} resource-minutes across {len(reachable_cells)} reachable half-hour cells (capacity {capacity})."
        )

    for day, envelopes in single_day_envelopes.items():
        boundaries = sorted(
            {boundary for lo, hi, _ in envelopes for boundary in (lo, hi)}
        )
        for start_index, start in enumerate(boundaries):
            for end in boundaries[start_index + 1 :]:
                forced_minutes = sum(
                    duration
                    for lo, hi, duration in envelopes
                    if lo >= start and hi <= end
                )
                window_capacity = capacity * (end - start)
                if forced_minutes > window_capacity:
                    issues.append(
                        f"{label}: WINDOW CAPACITY SHORTFALL — {forced_minutes} minutes are forced into {day} {start // 60:02d}:{start % 60:02d}–{end // 60:02d}:{end % 60:02d}, but capacity {capacity} permits only {window_capacity} minutes there."
                    )
                    return issues

    return issues


def _run_capacity_prechecks(
    entries,
    room_pool,
    phase,
    overlap_only,
    teacher_availability,
    teacher_employment_categories,
    room_type_by_room_id,
):
    """Return only necessary-condition failures for this submitted candidate model."""
    issues = []
    candidates_by_entry_teacher = []
    usable_entries = []
    entries_by_offering = {}
    room_types_enforced = not (overlap_only and phase == 1)
    available_room_type_ids = {
        room.get("roomTypeId") for room in room_pool or [] if room.get("roomTypeId")
    }

    for entry_index, entry in enumerate(entries):
        offering_key = (entry["sectionCode"], entry["subjectId"])
        entries_by_offering.setdefault(offering_key, []).append(entry_index)
        teacher_ids = entry.get("teacherOptions") or [entry["teacherId"]]
        valid_candidates_by_teacher = {}

        for teacher_id in teacher_ids:
            valid_candidates = []
            for candidate in entry["candidates"]:
                required_room_type_id = entry.get("requiredRoomTypeId")
                if (
                    room_pool
                    and room_types_enforced
                    and required_room_type_id
                    and required_room_type_id not in available_room_type_ids
                ):
                    continue
                if (
                    room_pool is None
                    and room_types_enforced
                    and required_room_type_id
                ):
                    candidate_room_type_id = room_type_by_room_id.get(
                        candidate.get("roomId"), {}
                    ).get("roomTypeId")
                    if candidate_room_type_id != required_room_type_id:
                        continue
                if not _candidate_is_within_phase_constraints(
                    phase,
                    teacher_id,
                    teacher_employment_categories,
                    candidate,
                    entry["durationMinutes"],
                    entry.get("isShs", False),
                ):
                    continue
                if teacher_id and not overlap_only:
                    eligible_teacher_ids = candidate.get("eligibleTeacherIds")
                    if (
                        eligible_teacher_ids is not None
                        and teacher_id not in eligible_teacher_ids
                    ):
                        continue
                    if not _candidate_is_within_teacher_constraints(
                        teacher_id,
                        teacher_availability,
                        teacher_employment_categories,
                        candidate,
                        entry["durationMinutes"],
                    ):
                        continue
                valid_candidates.append(candidate)

            valid_candidates_by_teacher[teacher_id] = valid_candidates

        usable_candidates = {}
        for candidates in valid_candidates_by_teacher.values():
            for candidate in candidates:
                usable_candidates[
                    (
                        candidate["day"],
                        candidate["startMinute"],
                        candidate.get("roomId"),
                    )
                ] = candidate
        candidates_by_entry_teacher.append(valid_candidates_by_teacher)
        if not usable_candidates:
            if phase == 3 and entry.get("isShs"):
                issues.append(
                    f"Entry {entry['id']} has no candidate placement within the Phase 3 SHS window (Monday-Friday, 07:00-18:00)."
                )
            else:
                issues.append(
                    f"Entry {entry['id']} has no candidate placement after phase, employment-window, and availability filtering."
                )
        usable_entries.append(
            {
                "id": entry["id"],
                "sectionCode": entry["sectionCode"],
                "subjectId": entry["subjectId"],
                "durationMinutes": entry["durationMinutes"],
                "candidates": list(usable_candidates.values()),
                "sectionConflictGroups": entry.get("sectionConflictGroups", []),
            }
        )

    members_by_section = {}
    members_by_conflict_group = {}
    for member in usable_entries:
        members_by_section.setdefault(member["sectionCode"], []).append(member)
        for group_id in member["sectionConflictGroups"]:
            members_by_conflict_group.setdefault(group_id, []).append(member)

    for section_code, members in members_by_section.items():
        issues.extend(
            _capacity_precheck_group(f"Section {section_code}", members, 1)
        )
    for group_id, members in members_by_conflict_group.items():
        issues.extend(
            _capacity_precheck_group(
                f"Shared section-conflict group {group_id}", members, 1
            )
        )

    members_by_teacher = {}
    for _, entry_indexes in entries_by_offering.items():
        options = entries[entry_indexes[0]].get("teacherOptions")
        if options:
            possible_teachers = set(options)
            for entry_index in entry_indexes:
                possible_teachers.intersection_update(
                    teacher_id
                    for teacher_id, candidates
                    in candidates_by_entry_teacher[entry_index].items()
                    if candidates
                )
            forced_teachers = possible_teachers if len(possible_teachers) == 1 else set()
        else:
            fixed_teacher = entries[entry_indexes[0]]["teacherId"]
            forced_teachers = {fixed_teacher} if fixed_teacher else set()

        for teacher_id in forced_teachers:
            for entry_index in entry_indexes:
                members_by_teacher.setdefault(teacher_id, []).append(
                    {
                        "id": entries[entry_index]["id"],
                        "durationMinutes": entries[entry_index]["durationMinutes"],
                        "candidates": candidates_by_entry_teacher[entry_index].get(
                            teacher_id, []
                        ),
                    }
                )

    for teacher_id, members in members_by_teacher.items():
        if teacher_employment_categories.get(teacher_id) == "full_time":
            workload = sum(member["durationMinutes"] for member in members)
            weekly_capacity = len(WEEKDAYS) * (18 - 7) * 60
            if workload > weekly_capacity:
                issues.append(
                    f"Teacher {teacher_id} requires {workload} minutes, but the weekday 7:00–18:00 window provides at most {weekly_capacity} minutes."
                )
        issues.extend(
            _capacity_precheck_group(f"Teacher {teacher_id}", members, 1)
        )

    if room_pool:
        issues.extend(
            _capacity_precheck_group("All rooms", usable_entries, len(room_pool))
        )
        if room_types_enforced:
            required_types = {
                entry.get("requiredRoomTypeId")
                for entry in entries
                if entry.get("requiredRoomTypeId")
            }
            for room_type_id in sorted(required_types):
                members = [
                    usable_entries[index]
                    for index, entry in enumerate(entries)
                    if entry.get("requiredRoomTypeId") == room_type_id
                ]
                room_count = sum(
                    1
                    for room in room_pool
                    if room.get("roomTypeId") == room_type_id
                )
                room_type_name = next(
                    (
                        room_type_by_room_id[room["roomId"]]["roomTypeName"]
                        for room in room_pool
                        if room.get("roomTypeId") == room_type_id
                        and room["roomId"] in room_type_by_room_id
                    ),
                    room_type_id,
                )
                if room_count == 0:
                    issues.append(
                        f"Room type {room_type_name}: NO COMPATIBLE ROOMS CONFIGURED for {len(members)} required meetings (inventory is 0)."
                    )
                else:
                    issues.extend(
                        _capacity_precheck_group(
                            f"Room type {room_type_name}", members, room_count
                        )
                    )

    entry_diagnostics = []
    availability_filtered_candidates = 0
    for entry, member in zip(entries, usable_entries):
        available_candidates = len(member["candidates"])
        candidate_count = len(entry["candidates"])
        required_room_type_id = entry.get("requiredRoomTypeId")
        if (
            room_pool
            and room_types_enforced
            and required_room_type_id
            and required_room_type_id not in available_room_type_ids
        ):
            candidate_count = 0
        availability_filtered_candidates += max(
            0, candidate_count - available_candidates
        )
        entry_diagnostics.append(
            {
                "id": entry["id"],
                "sectionCode": entry["sectionCode"],
                "subjectId": entry["subjectId"],
                "teacherId": entry["teacherId"],
                "durationMinutes": entry["durationMinutes"],
                "sectionConflictGroups": entry.get("sectionConflictGroups", []),
                "candidateCount": candidate_count,
                "availableCandidates": available_candidates,
            }
        )
    entry_diagnostics.sort(
        key=lambda item: (item["availableCandidates"], item["candidateCount"])
    )
    diagnostics = {
        "entries": entry_diagnostics,
        "zeroAvailableEntries": [
            item for item in entry_diagnostics if item["availableCandidates"] == 0
        ],
        "mostConstrainedEntries": entry_diagnostics[:10],
        "availabilityFilteredCandidates": availability_filtered_candidates,
    }
    return list(dict.fromkeys(issues))[:20], diagnostics


def _solve(payload):
    request_entries = _validate_request(payload)
    room_pool = _validate_room_pool(payload)
    candidate_count = _count_expanded_candidates(request_entries, room_pool)
    if room_pool is None and candidate_count > MAX_EXPANDED_CANDIDATES:
        raise RequestError(
            "The room inventory expands the model beyond the candidate limit."
        )
    entries = (
        request_entries
        if room_pool is not None
        else _expand_room_pool_candidates(request_entries, None)
    )
    phase = payload.get("phase", 0)
    overlap_only = payload.get("overlapOnly", False)
    solve_time_limit_seconds = (
        MAX_SOLVE_SECONDS
        if phase == 0 and not overlap_only
        else PHASE_SOLVE_SECONDS[phase]
    )
    requested_solve_time_limit = payload.get("solveTimeLimitSeconds")
    if requested_solve_time_limit is not None:
        if (
                not isinstance(requested_solve_time_limit, int)
                or isinstance(requested_solve_time_limit, bool)
                or requested_solve_time_limit < 1
                or requested_solve_time_limit > solve_time_limit_seconds
        ):
            raise RequestError("Invalid solveTimeLimitSeconds.")
        solve_time_limit_seconds = requested_solve_time_limit
    phase_zero_feasibility_first = phase == 0 and overlap_only
    phase_one_feasibility_first = phase == 1 and overlap_only
    phase_two_feasibility_first = (
            phase == 2 and overlap_only and room_pool is not None
    )
    phase_three_feasibility_first = (
        phase == 3 and overlap_only and room_pool is not None
    )
    feasibility_first = (
            phase_one_feasibility_first
            or phase_two_feasibility_first
            or phase_three_feasibility_first
    )
    teacher_availability = (
        {} if overlap_only else _validate_teacher_availability(payload, entries)
    )
    teacher_employment_categories = (
        {}
        if overlap_only and phase == 0
        else _validate_teacher_employment_categories(payload, entries)
    )
    room_type_by_room_id = (
        {} if overlap_only else _validate_room_type_by_room_id(payload)
    )
    if overlap_only and phase == 3 and room_pool is None:
        return 400, {
            "version": API_VERSION,
            "error": "Phase 3 requires the room inventory.",
        }
    if overlap_only and phase in (2, 3):
        room_type_by_room_id = _validate_room_type_by_room_id(payload)
    optimize_teacher_assignments = payload.get("optimizeTeacherAssignments", False)

    # Optional diagnostics/tuning flags.
    # seedHints: set to false to run phases 1/2 without hinting their seed times.
    seed_hints_enabled = payload.get("seedHints", True)
    if not isinstance(seed_hints_enabled, bool):
        raise RequestError("Invalid seedHints.")
    # logSearchProgress: set to true to print the CP-SAT search log.
    log_search_progress = payload.get("logSearchProgress", False)
    if not isinstance(log_search_progress, bool):
        raise RequestError("Invalid logSearchProgress.")

    capacity_issues, capacity_diagnostics = _run_capacity_prechecks(
        entries,
        room_pool,
        phase,
        overlap_only,
        teacher_availability,
        teacher_employment_categories,
        room_type_by_room_id,
    )
    if capacity_issues:
        full_time_workloads_by_teacher = {}
        for entry in entries:
            teacher_id = entry["teacherId"]
            if (
                teacher_id
                and not entry.get("teacherOptions")
                and teacher_employment_categories.get(teacher_id) == "full_time"
            ):
                full_time_workloads_by_teacher[teacher_id] = (
                    full_time_workloads_by_teacher.get(teacher_id, 0)
                    + entry["durationMinutes"]
                )
        full_time_teacher_workloads = [
            {
                "teacherId": teacher_id,
                "requiredMinutes": required_minutes,
                "weeklyWindowMinutes": len(WEEKDAYS) * (18 - 7) * 60,
                "exceedsWeeklyWindow": required_minutes
                > len(WEEKDAYS) * (18 - 7) * 60,
            }
            for teacher_id, required_minutes in sorted(
                full_time_workloads_by_teacher.items()
            )
        ]
        message = (
            "CP-SAT capacity precheck proved this submitted candidate model "
            "infeasible (inconclusive: false):\n- "
            + "\n- ".join(capacity_issues)
        )
        logger.warning("CP-SAT capacity precheck: %s", message)
        return 409, {
            "version": API_VERSION,
            "status": "INFEASIBLE",
            "inconclusive": False,
            "assignments": [],
            "error": message,
            "precheckIssues": capacity_issues,
            "entryDiagnostics": {
                **capacity_diagnostics,
                "fullTimeTeacherWorkloads": full_time_teacher_workloads,
            },
            **(
                {
                    "diagnosisContext": _build_diagnosis_context(
                        request_entries,
                        teacher_availability,
                        teacher_employment_categories,
                        room_type_by_room_id,
                        room_pool,
                    )
                }
                if not overlap_only
                else {}
            ),
        }

    if overlap_only and phase == 1:
        if room_pool is None:
            return 400, {
                "version": API_VERSION,
                "error": "Phase 1 requires the room inventory.",
            }
        return _solve_phase_one_from_scratch(
            entries,
            room_pool,
            teacher_employment_categories,
            solve_time_limit_seconds,
            candidate_count,
            seed_hints_enabled,
            log_search_progress,
            payload.get("allowSectionTeacherSwapping", False),
        )

    logger.info(
        "CP-SAT solve started: phase=%d entries=%d candidate_placements=%d max_time_seconds=%d feasibility_first=%s seed_hints=%s repair_hint=%s log_search_progress=%s",
        phase,
        len(entries),
        candidate_count,
        solve_time_limit_seconds,
        feasibility_first,
        seed_hints_enabled and phase in (1, 2, 3),
        seed_hints_enabled and phase in (1, 2, 3),
        log_search_progress,
    )
    model = cp_model.CpModel()
    intervals_by_section = {}
    intervals_by_section_conflict_group = {}
    intervals_by_teacher = {}
    intervals_by_room = {}
    entry_section_intervals = {}
    candidate_literals = {}
    room_choice_literals = {}
    teacher_choice_literals = {}
    objective_terms = []
    availability_filtered_candidate_count = 0
    entry_candidate_diagnostics = []
    hinted_teacher_offerings = set()
    seed_hint_entry_count = 0
    seed_hint_variable_count = 0
    seed_repair_assumptions = []
    seed_repair_assumption_keys = set()
    seed_repair_assumption_entries = {}
    seed_repair_locked_entries = set()
    seed_repair_entry_indexes_by_offering = {}

    offering_groups = {}
    for entry_index, entry in enumerate(entries):
        offering_key = (entry["sectionCode"], entry["subjectId"])
        offering_group = offering_groups.setdefault(
            offering_key,
            {
                "teacherId": entry["teacherId"],
                "teacherOptions": entry.get("teacherOptions"),
            },
        )
        seed_repair_entry_indexes_by_offering.setdefault(offering_key, set()).add(
            entry_index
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
            if (
                    teacher_id != offering_group["teacherId"]
                    and not feasibility_first
            ):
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
        if room_pool is not None:
            duration = entry["durationMinutes"]
            offering_key = (entry["sectionCode"], entry["subjectId"])
            candidate_teacher_ids = entry.get("teacherOptions") or [entry["teacherId"]]
            required_room_type_id = entry.get("requiredRoomTypeId")
            compatible_rooms = [
                room
                for room in room_pool
                if required_room_type_id is None
                   or room.get("roomTypeId") == required_room_type_id
            ]
            entry_literals = []
            selected_time_literals = []
            available_time_count = 0
            available_teacher_ids_by_candidate = {}

            for candidate_index, candidate in enumerate(entry["candidates"]):
                candidate_literals_for_time = []
                candidate_teacher_ids_for_time = set()
                for teacher_index, teacher_id in enumerate(candidate_teacher_ids):
                    if not _candidate_is_within_phase_constraints(
                            phase,
                            teacher_id,
                            teacher_employment_categories,
                            candidate,
                            duration,
                            entry.get("isShs", False),
                    ):
                        continue
                    eligible_teacher_ids = candidate.get("eligibleTeacherIds")
                    if (
                            not overlap_only
                            and teacher_id
                            and eligible_teacher_ids is not None
                            and teacher_id not in eligible_teacher_ids
                    ):
                        continue
                    if (
                            not overlap_only
                            and teacher_id
                            and not _candidate_is_within_teacher_constraints(
                        teacher_id,
                        teacher_availability,
                        teacher_employment_categories,
                        candidate,
                        duration,
                    )
                    ):
                        availability_filtered_candidate_count += len(
                            compatible_rooms
                        )
                        continue

                    literal = model.new_bool_var(
                        f"e{entry_index}_c{candidate_index}_t{teacher_index}"
                    )
                    if entry.get("teacherOptions"):
                        model.add(
                            literal
                            <= teacher_choice_literals[offering_key][teacher_id]
                        )
                    candidate_literals_for_time.append(literal)
                    candidate_teacher_ids_for_time.add(teacher_id)
                    entry_literals.append(literal)
                    candidate_literals[(entry_index, candidate_index, teacher_id)] = (
                        literal
                    )
                    candidate_penalty = candidate["penalty"] + candidate.get(
                        "teacherPenalties", {}
                    ).get(teacher_id, 0)
                    if not feasibility_first:
                        objective_terms.append(candidate_penalty * literal)

                if candidate_literals_for_time:
                    time_literal = model.new_bool_var(
                        f"e{entry_index}_c{candidate_index}_time"
                    )
                    model.add(time_literal == sum(candidate_literals_for_time))
                    selected_time_literals.append((candidate, time_literal))
                    available_teacher_ids_by_candidate[candidate_index] = (
                        candidate_teacher_ids_for_time
                    )
                    available_time_count += 1

            if entry_literals:
                model.add_exactly_one(entry_literals)
            else:
                model.add(False)

            seed_candidate = None
            seed_candidate_index = None
            exact_seed_candidates = [
                (candidate, time_literal)
                for candidate, time_literal in selected_time_literals
                if candidate.get("isSeedPlacement") is True
            ]
            if (
                    (
                        phase_one_feasibility_first
                        or phase_two_feasibility_first
                        or phase_three_feasibility_first
                    )
                    and seed_hints_enabled
                    and exact_seed_candidates
            ):
                seed_candidate = min(
                    exact_seed_candidates,
                    key=lambda item: item[0]["penalty"],
                )[0]
                seed_candidate_index = next(
                    index
                    for index, candidate in enumerate(entry["candidates"])
                    if candidate is seed_candidate
                )

            start_expression = sum(
                (
                        DAYS.index(candidate["day"]) * 24 * 60
                        + candidate["startMinute"]
                )
                * time_literal
                for candidate, time_literal in selected_time_literals
            )
            possible_starts = [
                DAYS.index(candidate["day"]) * 24 * 60 + candidate["startMinute"]
                for candidate, _ in selected_time_literals
            ]
            # Exact domain (only the allowed start times) instead of [min, max],
            # so no_overlap / cumulative propagation can reason about real values.
            start_domain = (
                cp_model.Domain.from_values(sorted(set(possible_starts)))
                if possible_starts
                else cp_model.Domain(0, 0)
            )
            start_variable = model.new_int_var_from_domain(
                start_domain,
                f"start_i{entry_index}",
            )
            model.add(start_variable == start_expression)
            if seed_candidate is not None:
                seed_start = (
                        DAYS.index(seed_candidate["day"]) * 24 * 60
                        + seed_candidate["startMinute"]
                )
                model.add_hint(start_variable, seed_start)
                seed_hint_entry_count += 1
                seed_hint_variable_count += 1
                seed_time_literal = next(
                    time_literal
                    for candidate, time_literal in selected_time_literals
                    if candidate is seed_candidate
                )
                for candidate, time_literal in selected_time_literals:
                    is_seed_time = candidate is seed_candidate
                    model.add_hint(time_literal, int(is_seed_time))
                    seed_hint_variable_count += 1
                    if is_seed_time and phase_one_feasibility_first:
                        seed_repair_assumptions.append(time_literal)
                        seed_repair_assumption_entries[time_literal.index] = {
                            entry_index
                        }
                        seed_repair_locked_entries.add(entry_index)

                seed_teacher_ids = available_teacher_ids_by_candidate.get(
                    seed_candidate_index, set()
                )
                preferred_teacher_id = seed_candidate.get("preferredTeacherId")
                if preferred_teacher_id not in seed_teacher_ids:
                    preferred_teacher_id = entry["teacherId"]
                if preferred_teacher_id not in seed_teacher_ids and seed_teacher_ids:
                    preferred_teacher_id = sorted(
                        seed_teacher_ids, key=lambda teacher_id: str(teacher_id)
                    )[0]
                for candidate_index, _ in enumerate(entry["candidates"]):
                    for teacher_id in candidate_teacher_ids:
                        candidate_literal = candidate_literals.get(
                            (entry_index, candidate_index, teacher_id)
                        )
                        if candidate_literal is None:
                            continue
                        is_seed_assignment = (
                            candidate_index == seed_candidate_index
                            and teacher_id == preferred_teacher_id
                        )
                        model.add_hint(
                            candidate_literal, int(is_seed_assignment)
                        )
                        seed_hint_variable_count += 1
                teacher_choices = teacher_choice_literals.get(offering_key, {})
                if (
                        preferred_teacher_id in teacher_choices
                        and preferred_teacher_id
                        in available_teacher_ids_by_candidate.get(
                    seed_candidate_index, set()
                )
                        and offering_key not in hinted_teacher_offerings
                ):
                    model.add_hint(teacher_choices[preferred_teacher_id], 1)
                    hinted_teacher_offerings.add(offering_key)
                    seed_hint_variable_count += 1
                    if (
                            phase_one_feasibility_first
                            and offering_key not in seed_repair_assumption_keys
                    ):
                        seed_repair_assumptions.append(
                            teacher_choices[preferred_teacher_id]
                        )
                        seed_repair_assumption_entries[
                            teacher_choices[preferred_teacher_id].index
                        ] = seed_repair_entry_indexes_by_offering.get(
                            offering_key, set()
                        )
                        seed_repair_assumption_keys.add(offering_key)
            section_interval = model.new_fixed_size_interval_var(
                start_variable,
                duration,
                f"section_i{entry_index}",
            )
            entry_section_intervals[entry_index] = section_interval
            intervals_by_section.setdefault(entry["sectionCode"], []).append(
                section_interval
            )
            for group_id in entry.get("sectionConflictGroups", []):
                intervals_by_section_conflict_group.setdefault(group_id, []).append(
                    section_interval
                )

            if entry.get("teacherOptions"):
                for teacher_index, teacher_id in enumerate(candidate_teacher_ids):
                    interval = model.new_optional_fixed_size_interval_var(
                        start_variable,
                        duration,
                        teacher_choice_literals[offering_key][teacher_id],
                        f"teacher_i{entry_index}_t{teacher_index}",
                    )
                    intervals_by_teacher.setdefault(teacher_id, []).append(interval)
            elif entry["teacherId"]:
                interval = model.new_fixed_size_interval_var(
                    start_variable,
                    duration,
                    f"teacher_i{entry_index}",
                )
                intervals_by_teacher.setdefault(entry["teacherId"], []).append(
                    interval
                )

            entry_room_literals = []
            preferred_room_ids = {
                candidate.get("preferredRoomId")
                for candidate in entry["candidates"]
            }
            for room_index, room in enumerate(compatible_rooms):
                room_literal = model.new_bool_var(
                    f"e{entry_index}_r{room_index}"
                )
                room_choice_literals[(entry_index, room["roomId"])] = room_literal
                if seed_candidate is not None:
                    seed_room_id = seed_candidate.get("preferredRoomId")
                    seed_room_is_compatible = any(
                        compatible_room["roomId"] == seed_room_id
                        for compatible_room in compatible_rooms
                    )
                    if seed_room_is_compatible:
                        is_seed_room = room["roomId"] == seed_room_id
                        model.add_hint(room_literal, int(is_seed_room))
                        seed_hint_variable_count += 1
                        if is_seed_room and phase_one_feasibility_first:
                            seed_repair_assumptions.append(room_literal)
                            seed_repair_assumption_entries[room_literal.index] = {
                                entry_index
                            }
                entry_room_literals.append(room_literal)
                interval = model.new_optional_fixed_size_interval_var(
                    start_variable,
                    duration,
                    room_literal,
                    f"room_i{entry_index}_r{room_index}",
                )
                intervals_by_room.setdefault(room["roomId"], []).append(interval)

            if entry_room_literals:
                model.add_exactly_one(entry_room_literals)
            else:
                model.add(False)

            if not feasibility_first and len(preferred_room_ids) == 1:
                preferred_room_id = next(iter(preferred_room_ids))
                room_penalties = {
                    min(1_000_000, candidate["penalty"] + 5)
                    - candidate["penalty"]
                    for candidate in entry["candidates"]
                }
                if len(room_penalties) == 1:
                    room_penalty = next(iter(room_penalties))
                    for room in compatible_rooms:
                        if room["roomId"] != preferred_room_id and room_penalty:
                            objective_terms.append(
                                room_penalty
                                * room_choice_literals[(entry_index, room["roomId"])]
                            )
                else:
                    for candidate, time_literal in selected_time_literals:
                        room_penalty = (
                                min(1_000_000, candidate["penalty"] + 5)
                                - candidate["penalty"]
                        )
                        for room in compatible_rooms:
                            if room["roomId"] == preferred_room_id or not room_penalty:
                                continue
                            room_literal = room_choice_literals[
                                (entry_index, room["roomId"])
                            ]
                            conjunction = model.new_bool_var(
                                f"e{entry_index}_pref_{len(objective_terms)}"
                            )
                            model.add(conjunction <= time_literal)
                            model.add(conjunction <= room_literal)
                            model.add(conjunction >= time_literal + room_literal - 1)
                            objective_terms.append(room_penalty * conjunction)
            elif not feasibility_first:
                for candidate, time_literal in selected_time_literals:
                    room_penalty = (
                            min(1_000_000, candidate["penalty"] + 5)
                            - candidate["penalty"]
                    )
                    preferred_room_id = candidate.get("preferredRoomId")
                    for room in compatible_rooms:
                        if room["roomId"] == preferred_room_id or not room_penalty:
                            continue
                        room_literal = room_choice_literals[
                            (entry_index, room["roomId"])
                        ]
                        conjunction = model.new_bool_var(
                            f"e{entry_index}_pref_{len(objective_terms)}"
                        )
                        model.add(conjunction <= time_literal)
                        model.add(conjunction <= room_literal)
                        model.add(conjunction >= time_literal + room_literal - 1)
                        objective_terms.append(room_penalty * conjunction)

            entry_candidate_diagnostics.append(
                {
                    "id": entry["id"],
                    "sectionCode": entry["sectionCode"],
                    "subjectId": entry["subjectId"],
                    "teacherId": entry["teacherId"],
                    "durationMinutes": duration,
                    "sectionConflictGroups": entry.get("sectionConflictGroups", []),
                    "candidateCount": len(entry["candidates"]) * len(compatible_rooms),
                    "availableCandidates": available_time_count * len(compatible_rooms),
                }
            )
            continue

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
                if not _candidate_is_within_phase_constraints(
                        phase,
                        teacher_id,
                        teacher_employment_categories,
                        candidate,
                        duration,
                        entry.get("isShs", False),
                ):
                    model.add(literal == 0)
                elif (
                        not overlap_only
                        and teacher_id
                        and eligible_teacher_ids is not None
                        and teacher_id not in eligible_teacher_ids
                ):
                    model.add(literal == 0)
                elif (
                        not overlap_only
                        and teacher_id
                        and not _candidate_is_within_teacher_constraints(
                    teacher_id,
                    teacher_availability,
                    teacher_employment_categories,
                    candidate,
                    duration,
                )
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
                if not feasibility_first:
                    objective_terms.append(candidate_penalty * literal)
                candidate_literals[(entry_index, candidate_index, teacher_id)] = (
                    literal
                )
            if candidate_has_available_teacher:
                available_candidate_count += 1
        if literals:
            model.add_exactly_one(literals)
        else:
            model.add(False)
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

    resource_interval_groups = [
        *intervals_by_section.values(),
        *intervals_by_section_conflict_group.values(),
        *intervals_by_teacher.values(),
        *intervals_by_room.values(),
    ]
    for resource_intervals in resource_interval_groups:
        model.add_no_overlap(resource_intervals)

    # Redundant room-capacity constraints (room-pool mode only).
    # They don't change which schedules are valid; they let the solver detect
    # "N classes at once but fewer than N compatible rooms" by propagation
    # instead of discovering it one conflict at a time.
    if room_pool is not None and entry_section_intervals:
        capacity_by_type = {}
        for room in room_pool:
            room_type_id = room.get("roomTypeId")
            if room_type_id is not None:
                capacity_by_type[room_type_id] = (
                        capacity_by_type.get(room_type_id, 0) + 1
                )

        intervals_by_required_type = {}
        for entry_index, entry in enumerate(entries):
            required_type_id = entry.get("requiredRoomTypeId")
            if required_type_id is None or entry_index not in entry_section_intervals:
                continue
            intervals_by_required_type.setdefault(required_type_id, []).append(
                entry_section_intervals[entry_index]
            )

        for required_type_id, type_intervals in intervals_by_required_type.items():
            type_capacity = capacity_by_type.get(required_type_id, 0)
            if type_capacity <= 0:
                # No compatible room: already infeasible via the per-entry room constraint.
                continue
            model.add_cumulative(
                type_intervals, [1] * len(type_intervals), type_capacity
            )

        all_room_intervals = list(entry_section_intervals.values())
        model.add_cumulative(
            all_room_intervals, [1] * len(all_room_intervals), len(room_pool)
        )

    if not feasibility_first:
        model.minimize(sum(objective_terms))
    def configure_solver(solver, time_limit, worker_count):
        solver.parameters.max_time_in_seconds = time_limit
        solver.parameters.num_search_workers = worker_count
        solver.parameters.random_seed = 17
        if seed_hints_enabled and phase in (1, 2, 3):
            solver.parameters.repair_hint = True
            solver.parameters.hint_conflict_limit = 1000
        if log_search_progress:
            solver.parameters.log_search_progress = True
        if room_pool is not None:
            solver.parameters.cp_model_probing_level = 0

    incumbent = _FeasibleSolutionSnapshot(
        candidate_literals,
        room_choice_literals,
        has_objective=not feasibility_first,
        entries=entries,
        room_pool=room_pool,
        stop_on_first_valid=(
            phase_zero_feasibility_first
            or phase_one_feasibility_first
            or phase_three_feasibility_first
        ),
        phase=phase,
    )
    solve_started = time.monotonic()
    seed_repair_attempted = (
        phase_one_feasibility_first and bool(seed_repair_assumptions)
    )
    seed_repair_rounds = 0
    seed_repair_released_assumption_count = 0
    seed_repair_released_entries = set()
    if seed_repair_attempted:
        repair_budget = min(
            PHASE_ONE_SEED_REPAIR_SECONDS, solve_time_limit_seconds
        )
        repair_deadline = solve_started + repair_budget
        active_repair_assumptions = list(seed_repair_assumptions)

        while (
            active_repair_assumptions
            and seed_repair_rounds < PHASE_ONE_SEED_REPAIR_MAX_ROUNDS
        ):
            repair_time_remaining = repair_deadline - time.monotonic()
            if repair_time_remaining <= 0.01:
                break

            seed_repair_rounds += 1
            attempt_time_limit = min(
                PHASE_ONE_SEED_REPAIR_ROUND_SECONDS,
                repair_time_remaining,
            )
            model.clear_assumptions()
            model.add_assumptions(active_repair_assumptions)
            solver = cp_model.CpSolver()
            configure_solver(solver, attempt_time_limit, 1)
            active_seed_entry_indexes = set()
            for assumption in active_repair_assumptions:
                active_seed_entry_indexes.update(
                    seed_repair_assumption_entries.get(assumption.index, set())
                )
            logger.info(
                "CP-SAT phase-1 seed-repair round started: round=%d locked_seed_entries=%d assumptions=%d max_time_seconds=%.3f workers=1",
                seed_repair_rounds,
                len(active_seed_entry_indexes),
                len(active_repair_assumptions),
                attempt_time_limit,
            )
            status = solver.solve(model, incumbent)
            logger.info(
                "CP-SAT phase-1 seed-repair round finished: round=%d status=%s elapsed_seconds=%.3f",
                seed_repair_rounds,
                solver.status_name(status),
                time.monotonic() - solve_started,
            )
            if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) or (
                status == cp_model.UNKNOWN and incumbent.solution_count > 0
            ):
                break
            if status != cp_model.INFEASIBLE:
                break

            core_references = solver.sufficient_assumptions_for_infeasibility()
            core_indices = {
                reference if reference >= 0 else -reference - 1
                for reference in core_references
            }
            core_assumptions = [
                assumption
                for assumption in active_repair_assumptions
                if assumption.index in core_indices
            ]
            if not core_assumptions:
                logger.info(
                    "CP-SAT phase-1 seed-repair found no relaxable seed assumptions in the infeasibility core"
                )
                break

            released_assumption_indices = {
                assumption.index for assumption in core_assumptions
            }
            for assumption_index in released_assumption_indices:
                seed_repair_released_entries.update(
                    seed_repair_assumption_entries.get(assumption_index, set())
                )
            active_repair_assumptions = [
                assumption
                for assumption in active_repair_assumptions
                if assumption.index not in released_assumption_indices
            ]
            seed_repair_released_assumption_count += len(core_assumptions)
            logger.info(
                "CP-SAT phase-1 seed-repair relaxed infeasibility core: round=%d released_assumptions=%d implicated_entries=%d remaining_assumptions=%d",
                seed_repair_rounds,
                len(core_assumptions),
                len(seed_repair_released_entries),
                len(active_repair_assumptions),
            )

        if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE) and not (
            status == cp_model.UNKNOWN and incumbent.solution_count > 0
        ):
            model.clear_assumptions()
            remaining_time = solve_time_limit_seconds - (
                time.monotonic() - solve_started
            )
            if remaining_time > 0.01:
                solver = cp_model.CpSolver()
                configure_solver(solver, remaining_time, 8)
                logger.info(
                    "CP-SAT phase-1 unrestricted fallback started: remaining_time_seconds=%.3f released_assumptions=%d released_entries=%d",
                    remaining_time,
                    seed_repair_released_assumption_count,
                    len(seed_repair_released_entries),
                )
                status = solver.solve(model, incumbent)
            else:
                status = cp_model.UNKNOWN
    else:
        solver = cp_model.CpSolver()
        configure_solver(solver, solve_time_limit_seconds, 8)
        status = solver.solve(model, incumbent)
    elapsed_seconds = time.monotonic() - solve_started
    status_name = solver.status_name(status)
    has_saved_incumbent = incumbent.solution_count > 0
    if status == cp_model.UNKNOWN and has_saved_incumbent:
        status_name = "FEASIBLE"
    logger.info(
        "CP-SAT solve finished: status=%s elapsed_seconds=%.3f branches=%d search_conflicts=%d stopped_on_first_valid_schedule=%s seed_hint_entries=%d seed_hint_variables=%d seed_repair_attempted=%s seed_repair_rounds=%d seed_repair_locked_entries=%d seed_repair_released_assumptions=%d seed_repair_released_entries=%d",
        status_name,
        elapsed_seconds,
        solver.num_branches,
        solver.num_conflicts,
        (phase_zero_feasibility_first or phase_one_feasibility_first)
        and has_saved_incumbent,
        seed_hint_entry_count,
        seed_hint_variable_count,
        seed_repair_attempted,
        seed_repair_rounds,
        len(seed_repair_locked_entries),
        seed_repair_released_assumption_count,
        len(seed_repair_released_entries),
        )
    if status not in (cp_model.OPTIMAL, cp_model.FEASIBLE) and not (
            status == cp_model.UNKNOWN and has_saved_incumbent
    ):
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
            # True when the solver hit its limit without proving infeasibility.
            "inconclusive": status == cp_model.UNKNOWN,
            "assignments": [],
            **(
                {
                    "diagnosisContext": _build_diagnosis_context(
                        request_entries,
                        teacher_availability,
                        teacher_employment_categories,
                        room_type_by_room_id,
                        room_pool,
                    )
                }
                if status == cp_model.INFEASIBLE and not overlap_only
                else {}
            ),
            "entryDiagnostics": {
                "entries": entry_candidate_diagnostics,
                "zeroAvailableEntries": zero_candidate_entries,
                "mostConstrainedEntries": most_constrained_entries,
                "availabilityFilteredCandidates": availability_filtered_candidate_count,
            },
        }

    selected_candidates_by_entry = {}
    for entry_index, candidate_index, teacher_id in incumbent.selected_candidates:
        if (
                entry_index in selected_candidates_by_entry
                or entry_index < 0
                or entry_index >= len(entries)
                or candidate_index < 0
                or candidate_index >= len(entries[entry_index]["candidates"])
        ):
            selected_candidates_by_entry = {}
            break
        selected_candidates_by_entry[entry_index] = (candidate_index, teacher_id)

    selected_rooms_by_entry = {}
    room_ids = {room["roomId"] for room in room_pool or []}
    for entry_index, room_id in incumbent.selected_rooms:
        if (
                entry_index in selected_rooms_by_entry
                or entry_index < 0
                or entry_index >= len(entries)
        ):
            selected_rooms_by_entry = {}
            break
        selected_rooms_by_entry[entry_index] = room_id

    has_complete_incumbent = (
            incumbent.solution_count > 0
            and len(selected_candidates_by_entry) == len(entries)
            and (
                    room_pool is None
                    or (
                            len(selected_rooms_by_entry) == len(entries)
                            and all(
                        room_id in room_ids
                        for room_id in selected_rooms_by_entry.values()
                    )
                    )
            )
    )
    if not has_complete_incumbent:
        logger.error(
            "CP-SAT returned %s without a complete saved feasible incumbent.",
            status_name,
        )
        return 500, {
            "version": API_VERSION,
            "error": (
                "CP-SAT found a feasible status but did not provide a complete "
                "saved assignment; no schedule was returned."
            ),
        }

    assignments = []
    for entry_index, entry in enumerate(entries):
        candidate_index, teacher_id = selected_candidates_by_entry[entry_index]
        candidate = entry["candidates"][candidate_index]
        if room_pool is not None:
            selected_room_id = selected_rooms_by_entry[entry_index]
            selected_room = next(
                room for room in room_pool if room["roomId"] == selected_room_id
            )
            assignment = {
                key: value
                for key, value in candidate.items()
                if key not in ("preferredRoomId", "isSeedPlacement")
            }
            assignments.append(
                {
                    "id": entry["id"],
                    "teacherId": teacher_id,
                    **assignment,
                    "roomId": selected_room["roomId"],
                    "roomName": selected_room["roomName"],
                }
            )
        else:
            assignments.append(
                {"id": entry["id"], "teacherId": teacher_id, **candidate}
            )

    solution_issues = _validate_solution_assignments(
        entries, assignments, room_pool, phase
    )
    if any(solution_issues.values()):
        logger.error(
            "CP-SAT saved feasible incumbent failed independent validation: %s",
            json.dumps(solution_issues, separators=(",", ":")),
        )
        return 500, {
            "version": API_VERSION,
            "status": status_name,
            "error": (
                "CP-SAT's saved feasible solution failed independent hard-constraint "
                "validation; no schedule was returned."
            ),
            "validationIssues": solution_issues,
        }

    return 200, {
        "version": API_VERSION,
        "status": status_name,
        "assignments": assignments,
        "objective": incumbent.saved_objective,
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
                "isShs": entry.get("isShs", False),
                "sectionConflictGroups": entry.get("sectionConflictGroups", []),
                **(
                    {"requiredRoomTypeId": entry["requiredRoomTypeId"]}
                    if entry.get("requiredRoomTypeId") is not None
                    else {}
                ),
                "candidates": candidates_for_validation,
            }
        )

    teacher_ids = {
        teacher_id
        for entry in entries_for_validation
        for teacher_id in [entry["teacherId"], *entry.get("teacherOptions", [])]
        if teacher_id
    }
    teacher_employment_categories = context.get("teacherEmploymentCategories")
    if teacher_employment_categories is None:
        teacher_employment_categories = {
            teacher_id: "part_time" for teacher_id in teacher_ids
        }

    diagnosis_payload = {
        "version": API_VERSION,
        "entries": entries_for_validation,
        "teacherAvailability": context.get("teacherAvailability"),
        "teacherEmploymentCategories": teacher_employment_categories,
        "allowSectionTeacherSwapping": any(
            entry.get("teacherOptions") is not None
            for entry in entries_for_validation
        ),
        **({"rooms": context["rooms"]} if "rooms" in context else {}),
    }
    request_entries = _validate_request(diagnosis_payload)
    room_pool = _validate_room_pool(diagnosis_payload)
    expanded_candidate_count = _count_expanded_candidates(request_entries, room_pool)
    if expanded_candidate_count > MAX_EXPANDED_CANDIDATES:
        raise RequestError(
            "The room inventory expands the diagnosis model beyond the candidate limit."
        )
    entries = _expand_room_pool_candidates(request_entries, room_pool)
    teacher_availability = _validate_teacher_availability(diagnosis_payload, entries)
    teacher_employment_categories = _validate_teacher_employment_categories(
        diagnosis_payload, entries
    )
    room_type_by_room_id = _validate_room_type_by_room_id(
        {"roomTypeByRoomId": context.get("roomTypeByRoomId")}
    )
    recommendations = diagnose_infeasibility(
        entries,
        teacher_availability,
        room_type_by_room_id,
        teacher_employment_categories,
    )
    return 200, {
        "version": API_VERSION,
        "recommendations": recommendations,
    }


class _PhaseOneFirstValidSolution(cp_model.CpSolverSolutionCallback):
    def __init__(self, entries, room_pool, placement_literals):
        super().__init__()
        self.entries = entries
        self.room_pool = room_pool
        self.placement_literals = placement_literals
        self.assignments = None
        self.rejected_solutions = 0

    def on_solution_callback(self):
        selected = [
            (entry_index, candidate_index, teacher_id)
            for (entry_index, candidate_index, teacher_id), literal
            in self.placement_literals.items()
            if self.boolean_value(literal)
        ]
        if len(selected) != len(self.entries):
            self.rejected_solutions += 1
            return

        selected.sort(
            key=lambda item: (
                DAYS.index(
                    self.entries[item[0]]["candidates"][item[1]]["day"]
                ),
                self.entries[item[0]]["candidates"][item[1]]["startMinute"],
                self.entries[item[0]]["candidates"][item[1]]["startMinute"]
                + self.entries[item[0]]["durationMinutes"],
                item[0],
            )
        )
        rooms = sorted(self.room_pool, key=lambda room: room["roomId"])
        active_rooms = []
        room_by_entry = {}
        current_day = None

        for entry_index, candidate_index, teacher_id in selected:
            entry = self.entries[entry_index]
            candidate = entry["candidates"][candidate_index]
            day = candidate["day"]
            start = candidate["startMinute"]
            end = start + entry["durationMinutes"]
            if day != current_day:
                active_rooms = []
                current_day = day
            active_rooms = [
                (active_end, room_id)
                for active_end, room_id in active_rooms
                if active_end > start
            ]
            occupied_room_ids = {room_id for _, room_id in active_rooms}
            room = next(
                (room for room in rooms if room["roomId"] not in occupied_room_ids),
                None,
            )
            if room is None:
                self.rejected_solutions += 1
                return

            assignment = {
                key: value
                for key, value in candidate.items()
                if key not in ("preferredRoomId", "isSeedPlacement")
            }
            assignment.update(
                {
                    "id": entry["id"],
                    "teacherId": teacher_id,
                    "roomId": room["roomId"],
                    "roomName": room["roomName"],
                }
            )
            room_by_entry[entry_index] = assignment
            active_rooms.append((end, room["roomId"]))

        assignments = [room_by_entry[index] for index in range(len(self.entries))]
        issues = _validate_solution_assignments(
            self.entries, assignments, self.room_pool
        )
        if any(issues.values()):
            self.rejected_solutions += 1
            return

        self.assignments = assignments
        self.stop_search()


def _select_consistent_phase_one_seed_hints(entries, room_pool, teacher_categories):
    hints = {}
    section_intervals = {}
    teacher_intervals = {}
    shared_group_intervals = {}
    room_intervals = []
    hinted_teachers = {}
    room_capacity = len(room_pool)

    def overlaps(existing, day, start, end):
        return any(
            day == other_day and start < other_end and other_start < end
            for other_day, other_start, other_end in existing
        )

    def exceeds_room_capacity(day, start, end):
        same_day = [
            (other_start, other_end)
            for other_day, other_start, other_end in room_intervals
            if other_day == day
        ]
        boundaries = {start, end}
        for other_start, other_end in same_day:
            boundaries.add(other_start)
            boundaries.add(other_end)
        for minute in boundaries:
            if start <= minute < end:
                concurrent = 1 + sum(
                    other_start <= minute < other_end
                    for other_start, other_end in same_day
                )
                if concurrent > room_capacity:
                    return True
        return False

    # Prefer constrained entries first so the soft hint set retains as many
    # useful placements as possible when the heuristic seed contains clashes.
    ordered_indexes = sorted(
        range(len(entries)),
        key=lambda index: (
            len(entries[index].get("teacherOptions") or [entries[index]["teacherId"]]),
            len(entries[index]["candidates"]),
            index,
        ),
    )
    for entry_index in ordered_indexes:
        entry = entries[entry_index]
        seed_candidates = [
            (candidate_index, candidate)
            for candidate_index, candidate in enumerate(entry["candidates"])
            if candidate.get("isSeedPlacement") is True
        ]
        if not seed_candidates:
            continue

        offering_key = (entry["sectionCode"], entry["subjectId"])
        teacher_ids = entry.get("teacherOptions") or [entry["teacherId"]]
        fixed_offering_teacher = hinted_teachers.get(offering_key)
        if fixed_offering_teacher is not None:
            teacher_ids = [fixed_offering_teacher] if fixed_offering_teacher in teacher_ids else []
        else:
            teacher_ids = sorted(
                teacher_ids,
                key=lambda teacher_id: (teacher_id != entry["teacherId"], str(teacher_id)),
            )

        selected = None
        for candidate_index, candidate in seed_candidates:
            day = candidate["day"]
            start = candidate["startMinute"]
            end = start + entry["durationMinutes"]
            if day not in DAYS or start < 7 * 60 or end > 22 * 60:
                continue

            for teacher_id in teacher_ids:
                if (
                    teacher_id
                    and teacher_categories.get(teacher_id) == "full_time"
                    and (
                        day not in WEEKDAYS
                        or start < 7 * 60
                        or end > 18 * 60
                    )
                ):
                    continue
                if overlaps(
                    section_intervals.get(entry["sectionCode"], []), day, start, end
                ):
                    continue
                if teacher_id and overlaps(
                    teacher_intervals.get(teacher_id, []), day, start, end
                ):
                    continue
                if any(
                    overlaps(
                        shared_group_intervals.get(group_id, []), day, start, end
                    )
                    for group_id in entry.get("sectionConflictGroups", [])
                ):
                    continue
                if exceeds_room_capacity(day, start, end):
                    continue
                selected = (candidate_index, teacher_id, day, start, end)
                break
            if selected is not None:
                break

        if selected is None:
            continue

        candidate_index, teacher_id, day, start, end = selected
        hints[entry_index] = (candidate_index, teacher_id)
        if entry.get("teacherOptions"):
            hinted_teachers[offering_key] = teacher_id
        section_intervals.setdefault(entry["sectionCode"], []).append(
            (day, start, end)
        )
        if teacher_id:
            teacher_intervals.setdefault(teacher_id, []).append((day, start, end))
        for group_id in entry.get("sectionConflictGroups", []):
            shared_group_intervals.setdefault(group_id, []).append((day, start, end))
        room_intervals.append((day, start, end))

    return hints


def _solve_phase_one_from_scratch(
    entries,
    room_pool,
    teacher_employment_categories,
    solve_time_limit_seconds,
    candidate_count,
    seed_hints_enabled,
    log_search_progress,
    allow_section_teacher_swapping,
):
    """Find a fresh phase-1 schedule, with interchangeable rooms colored afterward."""
    solve_started = time.monotonic()
    model = cp_model.CpModel()
    seed_hint_plan = (
        _select_consistent_phase_one_seed_hints(
            entries, room_pool, teacher_employment_categories
        )
        if seed_hints_enabled
        else {}
    )
    offerings = {}
    entry_offerings = []
    for entry_index, entry in enumerate(entries):
        key = (entry["sectionCode"], entry["subjectId"])
        offering = offerings.setdefault(
            key,
            {
                "teacherId": entry["teacherId"],
                "teacherOptions": entry.get("teacherOptions"),
                "entryIndexes": [],
            },
        )
        offering["entryIndexes"].append(entry_index)
        entry_offerings.append(key)

    has_teacher_alternatives = any(
        offering["teacherOptions"] for offering in offerings.values()
    )
    full_time_minutes_by_teacher = {}
    for entry in entries:
        teacher_id = entry["teacherId"]
        if (
            teacher_id
            and teacher_employment_categories.get(teacher_id) == "full_time"
        ):
            full_time_minutes_by_teacher[teacher_id] = (
                full_time_minutes_by_teacher.get(teacher_id, 0)
                + entry["durationMinutes"]
            )
    full_time_teacher_workloads = [
        {
            "teacherId": teacher_id,
            "requiredMinutes": required_minutes,
            "weeklyWindowMinutes": 5 * (18 - 7) * 60,
            "exceedsWeeklyWindow": required_minutes > 5 * (18 - 7) * 60,
        }
        for teacher_id, required_minutes in sorted(
            full_time_minutes_by_teacher.items()
        )
    ]
    workload_shortfalls = [
        workload
        for workload in full_time_teacher_workloads
        if workload["exceedsWeeklyWindow"]
    ]
    if workload_shortfalls and not has_teacher_alternatives:
        shortfall_details = "; ".join(
            f"{item['teacherId']} requires {item['requiredMinutes']} minutes, "
            f"but the weekday 7:00–18:00 window provides at most "
            f"{item['weeklyWindowMinutes']} minutes"
            for item in workload_shortfalls
        )
        message = (
            "Phase 1 is infeasible under the fixed teacher assignments: "
            + shortfall_details
            + "."
        )
        logger.warning("CP-SAT phase-1 workload precheck: %s", message)
        return 409, {
            "version": API_VERSION,
            "status": "INFEASIBLE",
            "error": message,
            "entryDiagnostics": {
                "fullTimeTeacherWorkloads": full_time_teacher_workloads,
            },
        }

    teacher_choice_literals = {}
    for offering_index, (key, offering) in enumerate(offerings.items()):
        teacher_options = offering["teacherOptions"]
        if not teacher_options:
            continue
        choices = {
            teacher_id: model.new_bool_var(
                f"phase1_offering_{offering_index}_teacher_{teacher_index}"
            )
            for teacher_index, teacher_id in enumerate(teacher_options)
        }
        model.add_exactly_one(list(choices.values()))
        teacher_choice_literals[key] = choices

    if allow_section_teacher_swapping:
        offerings_by_subject = {}
        for key, offering in offerings.items():
            offerings_by_subject.setdefault(key[1], []).append((key, offering))
        for subject_id, subject_offerings in offerings_by_subject.items():
            if not any(key in teacher_choice_literals for key, _ in subject_offerings):
                continue
            original_counts = {}
            for _, offering in subject_offerings:
                original_teacher_id = offering["teacherId"]
                if original_teacher_id:
                    original_counts[original_teacher_id] = (
                        original_counts.get(original_teacher_id, 0) + 1
                    )
            teacher_ids = set(original_counts)
            for key, _ in subject_offerings:
                teacher_ids.update(teacher_choice_literals.get(key, {}))
            for teacher_id in teacher_ids:
                selected_literals = []
                fixed_count = 0
                for key, offering in subject_offerings:
                    choices = teacher_choice_literals.get(key)
                    if choices is not None:
                        if teacher_id in choices:
                            selected_literals.append(choices[teacher_id])
                    elif offering["teacherId"] == teacher_id:
                        fixed_count += 1
                model.add(
                    sum(selected_literals)
                    == original_counts.get(teacher_id, 0) - fixed_count
                )

    placement_literals = {}
    intervals_by_section = {}
    intervals_by_teacher = {}
    intervals_by_section_conflict_group = {}
    room_intervals = []
    diagnostics = []
    hinted_teacher_choice_offerings = set()
    seed_hint_entry_count = 0
    seed_hint_variable_count = 0

    for entry_index, entry in enumerate(entries):
        offering_key = entry_offerings[entry_index]
        teacher_choices = teacher_choice_literals.get(offering_key)
        teacher_ids = (
            list(teacher_choices)
            if teacher_choices is not None
            else [entry["teacherId"]]
        )
        candidate_count_for_entry = len(entry["candidates"]) * len(teacher_ids)
        available_count_for_entry = 0
        placement_literals_for_entry = []
        intervals_by_candidate = {}

        for candidate_index, candidate in enumerate(entry["candidates"]):
            day = candidate["day"]
            start = candidate["startMinute"]
            end = start + entry["durationMinutes"]
            if (
                day not in DAYS
                or start < 7 * 60
                or end > 22 * 60
            ):
                continue

            for teacher_index, teacher_id in enumerate(teacher_ids):
                if teacher_id:
                    category = teacher_employment_categories[teacher_id]
                    if category == "full_time" and (
                        day not in WEEKDAYS
                        or start < 7 * 60
                        or end > 18 * 60
                    ):
                        continue

                literal = model.new_bool_var(
                    f"phase1_e{entry_index}_c{candidate_index}_t{teacher_index}"
                )
                if teacher_choices is not None:
                    model.add(literal <= teacher_choices[teacher_id])
                absolute_start = DAYS.index(day) * 24 * 60 + start
                interval = model.new_optional_fixed_size_interval_var(
                    absolute_start,
                    entry["durationMinutes"],
                    literal,
                    f"phase1_interval_e{entry_index}_c{candidate_index}_t{teacher_index}",
                )
                intervals_by_section.setdefault(entry["sectionCode"], []).append(
                    interval
                )
                if teacher_id:
                    intervals_by_teacher.setdefault(teacher_id, []).append(interval)
                for group_id in entry.get("sectionConflictGroups", []):
                    intervals_by_section_conflict_group.setdefault(
                        group_id, []
                    ).append(interval)
                room_intervals.append(interval)
                placement_literals[(entry_index, candidate_index, teacher_id)] = literal
                placement_literals_for_entry.append(literal)
                intervals_by_candidate[candidate_index] = interval
                available_count_for_entry += 1

        if placement_literals_for_entry:
            model.add_exactly_one(placement_literals_for_entry)
        else:
            model.add(False)

        if seed_hints_enabled and entry_index in seed_hint_plan:
            seed_candidate_index, preferred_teacher_id = seed_hint_plan[entry_index]
            seed_literal = (
                placement_literals.get(
                    (entry_index, seed_candidate_index, preferred_teacher_id)
                )
                if seed_candidate_index in intervals_by_candidate
                else None
            )
            if seed_literal is not None:
                model.add_hint(seed_literal, 1)
                seed_hint_entry_count += 1
                seed_hint_variable_count += 1
                if (
                    teacher_choices is not None
                    and offering_key not in hinted_teacher_choice_offerings
                ):
                    model.add_hint(teacher_choices[preferred_teacher_id], 1)
                    hinted_teacher_choice_offerings.add(offering_key)
                    seed_hint_variable_count += 1

        diagnostics.append(
            {
                "id": entry["id"],
                "sectionCode": entry["sectionCode"],
                "subjectId": entry["subjectId"],
                "teacherId": entry["teacherId"],
                "durationMinutes": entry["durationMinutes"],
                "sectionConflictGroups": entry.get("sectionConflictGroups", []),
                "candidateCount": candidate_count_for_entry * len(room_pool),
                "availableCandidates": available_count_for_entry * len(room_pool),
            }
        )

    for intervals in intervals_by_section.values():
        if len(intervals) > 1:
            model.add_no_overlap(intervals)
    for intervals in intervals_by_teacher.values():
        if len(intervals) > 1:
            model.add_no_overlap(intervals)
    for intervals in intervals_by_section_conflict_group.values():
        if len(intervals) > 1:
            model.add_no_overlap(intervals)
    model.add_cumulative(room_intervals, [1] * len(room_intervals), len(room_pool))

    repair_hint_enabled = seed_hints_enabled and seed_hint_variable_count > 0
    logger.info(
        "CP-SAT solve started: phase=1 entries=%d candidate_placements=%d rooms=%d max_time_seconds=%d feasibility_first=True seed_hint_entries=%d seed_hint_variables=%d repair_hint=%s log_search_progress=%s full_time_teacher_workloads=%s",
        len(entries),
        candidate_count,
        len(room_pool),
        solve_time_limit_seconds,
        seed_hint_entry_count,
        seed_hint_variable_count,
        repair_hint_enabled,
        log_search_progress,
        full_time_teacher_workloads,
    )
    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = solve_time_limit_seconds
    solver.parameters.num_search_workers = 8
    solver.parameters.random_seed = 0
    if repair_hint_enabled:
        solver.parameters.repair_hint = True
        solver.parameters.hint_conflict_limit = 1000
    solver.parameters.log_search_progress = log_search_progress
    incumbent = _PhaseOneFirstValidSolution(entries, room_pool, placement_literals)
    status = solver.solve(model, incumbent)
    elapsed_seconds = time.monotonic() - solve_started
    status_name = solver.status_name(status)
    logger.info(
        "CP-SAT phase-1 rebuilt solve finished: status=%s elapsed_seconds=%.3f branches=%d search_conflicts=%d saved_valid_schedule=%s rejected_incumbents=%d",
        status_name,
        elapsed_seconds,
        solver.num_branches,
        solver.num_conflicts,
        incumbent.assignments is not None,
        incumbent.rejected_solutions,
    )

    if incumbent.assignments is not None:
        return 200, {
            "version": API_VERSION,
            "status": "FEASIBLE",
            "assignments": incumbent.assignments,
        }

    diagnostics.sort(key=lambda item: (item["availableCandidates"], item["candidateCount"]))
    entry_diagnostics = {
        "entries": diagnostics,
        "fullTimeTeacherWorkloads": full_time_teacher_workloads,
        "zeroAvailableEntries": [
            item for item in diagnostics if item["availableCandidates"] == 0
        ],
        "mostConstrainedEntries": diagnostics[:10],
        "availabilityFilteredCandidates": max(
            0,
            sum(item["candidateCount"] for item in diagnostics)
            - sum(item["availableCandidates"] for item in diagnostics),
        ),
    }
    response_status = (
        "INFEASIBLE" if status == cp_model.INFEASIBLE else status_name
    )
    return 409, {
        "version": API_VERSION,
        "status": response_status,
        "error": (
            "CP-SAT did not find a feasible phase-1 schedule."
            if response_status == "INFEASIBLE"
            else "CP-SAT reached the phase-1 search limit without finding a schedule."
        ),
        "entryDiagnostics": entry_diagnostics,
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
        500: "500 Internal Server Error",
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