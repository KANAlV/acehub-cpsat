from ortools.sat.python import cp_model


DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday")
MAX_DIAGNOSIS_SECONDS = 8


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
    if teacher_employment_categories.get(teacher_id) != "full_time":
        return True
    start_minute = candidate["startMinute"]
    end_minute = start_minute + duration
    return (
        start_minute >= 7 * 60 and end_minute <= 18 * 60
    )


def _solve_relaxed(
    entries,
    teacher_availability,
    room_type_by_room_id,
    *,
    teacher_employment_categories=None,
    allow_additional_rooms=False,
    relax_teacher_conflicts=False,
    relax_teacher_availability=False,
    relax_section_conflicts=False,
    relax_section_conflict_groups=False,
    relax_room_conflicts=False,
):
    model = cp_model.CpModel()
    intervals_by_section = {}
    intervals_by_section_conflict_group = {}
    intervals_by_teacher = {}
    intervals_by_room = {}
    intervals_by_room_type = {}
    candidate_literals = {}
    added_rooms_by_type = {}
    offering_groups = {}

    for entry in entries:
        offering_key = (entry["sectionCode"], entry["subjectId"])
        offering_groups.setdefault(
            offering_key,
            {
                "teacherId": entry["teacherId"],
                "teacherOptions": entry.get("teacherOptions"),
            },
        )

    teacher_choice_literals = {}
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
            subject_teacher_ids.update(teacher_choice_literals[offering_key])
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

    rooms_by_type = {}
    names_by_type = {}
    for room_id, room_type in room_type_by_room_id.items():
        room_type_id = room_type["roomTypeId"]
        rooms_by_type.setdefault(room_type_id, set()).add(room_id)
        names_by_type[room_type_id] = room_type["roomTypeName"]

    for entry_index, entry in enumerate(entries):
        literals = []
        duration = entry["durationMinutes"]
        offering_key = (entry["sectionCode"], entry["subjectId"])
        candidate_teacher_ids = entry.get("teacherOptions") or [entry["teacherId"]]
        for candidate_index, candidate in enumerate(entry["candidates"]):
            for teacher_index, teacher_id in enumerate(candidate_teacher_ids):
                literal = model.new_bool_var(
                    f"e{entry_index}_c{candidate_index}_t{teacher_index}"
                )
                eligible_teacher_ids = candidate.get("eligibleTeacherIds")
                if (
                    teacher_id
                    and eligible_teacher_ids is not None
                    and teacher_id not in eligible_teacher_ids
                ):
                    model.add(literal == 0)
                elif (
                    teacher_id
                    and not relax_teacher_availability
                    and not _candidate_is_within_teacher_constraints(
                        teacher_id,
                        teacher_availability,
                        teacher_employment_categories or {},
                        candidate,
                        duration,
                    )
                ):
                    model.add(literal == 0)

                absolute_start = (
                    DAYS.index(candidate["day"]) * 24 * 60 + candidate["startMinute"]
                )
                interval = model.new_optional_fixed_size_interval_var(
                    absolute_start,
                    duration,
                    literal,
                    f"i{entry_index}_c{candidate_index}_t{teacher_index}",
                )
                if not relax_section_conflicts:
                    intervals_by_section.setdefault(entry["sectionCode"], []).append(
                        interval
                    )
                if not relax_section_conflict_groups:
                    for group_id in entry.get("sectionConflictGroups", []):
                        intervals_by_section_conflict_group.setdefault(
                            group_id, []
                        ).append(interval)
                if teacher_id and not relax_teacher_conflicts:
                    intervals_by_teacher.setdefault(teacher_id, []).append(interval)

                room_id = candidate["roomId"]
                room_type = room_type_by_room_id.get(room_id) if room_id else None
                if not relax_room_conflicts:
                    if allow_additional_rooms and room_type:
                        intervals_by_room_type.setdefault(
                            room_type["roomTypeId"], []
                        ).append(interval)
                    elif room_id:
                        intervals_by_room.setdefault(room_id, []).append(interval)

                if entry.get("teacherOptions"):
                    model.add(
                        literal <= teacher_choice_literals[offering_key][teacher_id]
                    )
                literals.append(literal)
                candidate_literals[(entry_index, candidate_index, teacher_id)] = literal
        model.add_exactly_one(literals)

    for resource_intervals in (
        *intervals_by_section.values(),
        *intervals_by_section_conflict_group.values(),
        *intervals_by_teacher.values(),
        *intervals_by_room.values(),
    ):
        model.add_no_overlap(resource_intervals)

    if allow_additional_rooms:
        for room_type_id, intervals in intervals_by_room_type.items():
            existing_room_count = len(rooms_by_type.get(room_type_id, set()))
            additional_rooms = model.new_int_var(
                0,
                len(entries),
                f"additional_rooms_{len(added_rooms_by_type)}",
            )
            capacity = model.new_int_var(
                existing_room_count,
                existing_room_count + len(entries),
                f"room_capacity_{len(added_rooms_by_type)}",
            )
            model.add(capacity == existing_room_count + additional_rooms)
            model.add_cumulative(
                intervals,
                [1] * len(intervals),
                capacity,
            )
            added_rooms_by_type[room_type_id] = additional_rooms
        model.minimize(sum(added_rooms_by_type.values()))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = MAX_DIAGNOSIS_SECONDS
    solver.parameters.num_search_workers = 4
    solver.parameters.random_seed = 17
    status = solver.solve(model)
    assignments = []
    if status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        for entry_index, entry in enumerate(entries):
            for candidate_index, candidate in enumerate(entry["candidates"]):
                candidate_teacher_ids = entry.get("teacherOptions") or [
                    entry["teacherId"]
                ]
                for teacher_id in candidate_teacher_ids:
                    if solver.value(
                        candidate_literals[(entry_index, candidate_index, teacher_id)]
                    ):
                        assignments.append(
                            {
                                "entry": entry,
                                "candidate": candidate,
                                "teacherId": teacher_id,
                                "start": DAYS.index(candidate["day"])
                                * 24
                                * 60
                                + candidate["startMinute"],
                            }
                        )
                        break
                if assignments and assignments[-1]["entry"] is entry:
                    break

    additional_rooms = []
    if allow_additional_rooms and status in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        additional_rooms = [
            {
                "roomTypeId": room_type_id,
                "roomTypeName": names_by_type[room_type_id],
                "count": solver.value(variable),
            }
            for room_type_id, variable in sorted(added_rooms_by_type.items())
            if solver.value(variable) > 0
        ]

    return solver.status_name(status), additional_rooms, assignments


def _diagnostic_conflicts(
    assignments,
    constraint,
    teacher_availability,
    teacher_employment_categories,
):
    conflicts = []
    conflicting_entry_ids = set()

    def record_conflict(conflict):
        conflicting_entry_ids.update(conflict["entryIds"])
        if len(conflicts) < 10:
            conflicts.append(conflict)

    if constraint == "teacher-availability":
        for assignment in assignments:
            teacher_id = assignment.get("teacherId")
            if not teacher_id or _candidate_is_within_teacher_constraints(
                teacher_id,
                teacher_availability,
                teacher_employment_categories,
                assignment["candidate"],
                assignment["entry"]["durationMinutes"],
            ):
                continue
            candidate = assignment["candidate"]
            record_conflict(
                {
                    "entryIds": [assignment["entry"]["id"]],
                    "sectionCodes": [assignment["entry"]["sectionCode"]],
                    "teacherId": teacher_id,
                    "day": candidate["day"],
                    "startMinute": candidate["startMinute"],
                    "endMinute": candidate["startMinute"]
                    + assignment["entry"]["durationMinutes"],
                }
            )
        return {
            "conflicts": conflicts,
            "entryIds": sorted(conflicting_entry_ids),
        }

    for first_index, first in enumerate(assignments):
        first_entry = first["entry"]
        first_teacher = first.get("teacherId", first_entry["teacherId"])
        first_room = first["candidate"]["roomId"]
        first_groups = set(first_entry.get("sectionConflictGroups", []))
        first_end = first["start"] + first_entry["durationMinutes"]
        for second in assignments[first_index + 1 :]:
            second_entry = second["entry"]
            second_teacher = second.get("teacherId", second_entry["teacherId"])
            second_room = second["candidate"]["roomId"]
            second_groups = set(second_entry.get("sectionConflictGroups", []))
            second_end = second["start"] + second_entry["durationMinutes"]
            overlap_start = max(first["start"], second["start"])
            overlap_end = min(first_end, second_end)
            if overlap_start >= overlap_end:
                continue

            conflict = {
                "entryIds": [first_entry["id"], second_entry["id"]],
                "sectionCodes": [
                    first_entry["sectionCode"],
                    second_entry["sectionCode"],
                ],
                "day": DAYS[overlap_start // (24 * 60)],
                "startMinute": overlap_start % (24 * 60),
                "endMinute": overlap_end % (24 * 60),
            }
            if (
                constraint == "section-overlap"
                and first_entry["sectionCode"] == second_entry["sectionCode"]
            ):
                record_conflict(conflict)
            elif (
                constraint == "teacher-overlap"
                and first_teacher
                and first_teacher == second_teacher
            ):
                record_conflict({**conflict, "teacherId": first_teacher})
            elif (
                constraint == "room-overlap" and first_room and first_room == second_room
            ):
                record_conflict({**conflict, "roomId": first_room})
            elif constraint == "section-conflict-group":
                shared_groups = sorted(first_groups & second_groups)
                if shared_groups:
                    record_conflict({**conflict, "groupIds": shared_groups})
    return {"conflicts": conflicts, "entryIds": sorted(conflicting_entry_ids)}


def _check_relaxation(
    constraint,
    entries,
    teacher_availability,
    teacher_employment_categories,
    room_type_by_room_id,
    **relaxed_constraints,
):
    status, _, assignments = _solve_relaxed(
        entries,
        teacher_availability,
        room_type_by_room_id,
        teacher_employment_categories=teacher_employment_categories,
        **relaxed_constraints,
    )
    diagnostic_conflicts = _diagnostic_conflicts(
        assignments,
        constraint,
        teacher_availability,
        teacher_employment_categories,
    )
    return {
        "constraint": constraint,
        "status": status,
        "conflicts": diagnostic_conflicts["conflicts"],
        "conflictingEntryCount": len(diagnostic_conflicts["entryIds"]),
        "_conflictingEntryIds": diagnostic_conflicts["entryIds"],
    }


def diagnose_infeasibility(
    entries,
    teacher_availability,
    room_type_by_room_id,
    teacher_employment_categories=None,
):
    teacher_employment_categories = teacher_employment_categories or {}
    room_status, additional_rooms, _ = _solve_relaxed(
        entries,
        teacher_availability,
        room_type_by_room_id,
        teacher_employment_categories=teacher_employment_categories,
        allow_additional_rooms=True,
    )
    constraint_checks = [
        _check_relaxation(
            "teacher-availability",
            entries,
            teacher_availability,
            teacher_employment_categories,
            room_type_by_room_id,
            relax_teacher_availability=True,
        ),
        _check_relaxation(
            "section-overlap",
            entries,
            teacher_availability,
            teacher_employment_categories,
            room_type_by_room_id,
            relax_section_conflicts=True,
        ),
        _check_relaxation(
            "teacher-overlap",
            entries,
            teacher_availability,
            teacher_employment_categories,
            room_type_by_room_id,
            relax_teacher_conflicts=True,
        ),
        _check_relaxation(
            "room-overlap",
            entries,
            teacher_availability,
            teacher_employment_categories,
            room_type_by_room_id,
            relax_room_conflicts=True,
        ),
        _check_relaxation(
            "section-conflict-group",
            entries,
            teacher_availability,
            teacher_employment_categories,
            room_type_by_room_id,
            relax_section_conflict_groups=True,
        ),
    ]
    conflicting_entry_ids = set()
    for check in constraint_checks:
        conflicting_entry_ids.update(check.pop("_conflictingEntryIds"))

    recommendations = {
        "status": room_status,
        "additionalRooms": additional_rooms,
        "conflictingEntryCount": len(conflicting_entry_ids),
        "constraintChecks": constraint_checks,
    }

    return recommendations