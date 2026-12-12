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


def _solve_relaxed(
    entries,
    teacher_availability,
    room_type_by_room_id,
    *,
    allow_additional_rooms=False,
    relax_teacher_conflicts=False,
):
    model = cp_model.CpModel()
    intervals_by_section = {}
    intervals_by_section_conflict_group = {}
    intervals_by_teacher = {}
    intervals_by_room = {}
    intervals_by_room_type = {}
    candidate_literals = {}
    added_rooms_by_type = {}

    rooms_by_type = {}
    names_by_type = {}
    for room_id, room_type in room_type_by_room_id.items():
        room_type_id = room_type["roomTypeId"]
        rooms_by_type.setdefault(room_type_id, set()).add(room_id)
        names_by_type[room_type_id] = room_type["roomTypeName"]

    for entry_index, entry in enumerate(entries):
        literals = []
        duration = entry["durationMinutes"]
        for candidate_index, candidate in enumerate(entry["candidates"]):
            literal = model.new_bool_var(f"e{entry_index}_c{candidate_index}")
            eligible_teacher_ids = candidate.get("eligibleTeacherIds")
            if (
                eligible_teacher_ids is not None
                and entry["teacherId"] not in eligible_teacher_ids
            ):
                model.add(literal == 0)
            elif entry["teacherId"] and not _candidate_is_within_availability(
                teacher_availability[entry["teacherId"]], candidate, duration
            ):
                model.add(literal == 0)

            absolute_start = (
                DAYS.index(candidate["day"]) * 24 * 60 + candidate["startMinute"]
            )
            interval = model.new_optional_fixed_size_interval_var(
                absolute_start,
                duration,
                literal,
                f"i{entry_index}_c{candidate_index}",
            )
            intervals_by_section.setdefault(entry["sectionCode"], []).append(interval)
            for group_id in entry.get("sectionConflictGroups", []):
                intervals_by_section_conflict_group.setdefault(group_id, []).append(
                    interval
                )
            if entry["teacherId"] and not relax_teacher_conflicts:
                intervals_by_teacher.setdefault(entry["teacherId"], []).append(interval)

            room_id = candidate["roomId"]
            room_type = room_type_by_room_id.get(room_id) if room_id else None
            if allow_additional_rooms and room_type:
                intervals_by_room_type.setdefault(room_type["roomTypeId"], []).append(
                    interval
                )
            elif room_id:
                intervals_by_room.setdefault(room_id, []).append(interval)

            literals.append(literal)
            candidate_literals[(entry_index, candidate_index)] = literal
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
                if solver.value(candidate_literals[(entry_index, candidate_index)]):
                    assignments.append(
                        {
                            "entry": entry,
                            "candidate": candidate,
                            "start": DAYS.index(candidate["day"])
                            * 24
                            * 60
                            + candidate["startMinute"],
                        }
                    )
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


def _teacher_reassignment(assignments):
    overlaps = []
    for first_index, first in enumerate(assignments):
        first_entry = first["entry"]
        first_teacher = first_entry["teacherId"]
        if not first_teacher:
            continue
        first_end = first["start"] + first_entry["durationMinutes"]
        for second in assignments[first_index + 1 :]:
            second_entry = second["entry"]
            if second_entry["teacherId"] != first_teacher:
                continue
            second_end = second["start"] + second_entry["durationMinutes"]
            if first["start"] < second_end and second["start"] < first_end:
                overlaps.append(
                    {
                        "teacherId": first_teacher,
                        "entryIds": [first_entry["id"], second_entry["id"]],
                        "sectionCodes": [
                            first_entry["sectionCode"],
                            second_entry["sectionCode"],
                        ],
                    }
                )

    if not overlaps:
        return None
    return {
        "status": "POTENTIALLY_HELPFUL",
        "conflicts": overlaps[:10],
        "message": (
            "Reassign one of the overlapping classes to another qualified, "
            "available teacher. The API cannot verify an alternative teacher "
            "because eligible-teacher data was not included in the request."
        ),
    }


def diagnose_infeasibility(entries, teacher_availability, room_type_by_room_id):
    room_status, additional_rooms, _ = _solve_relaxed(
        entries,
        teacher_availability,
        room_type_by_room_id,
        allow_additional_rooms=True,
    )
    recommendations = {
        "status": room_status,
        "additionalRooms": additional_rooms,
    }

    if room_status == "INFEASIBLE":
        _, _, teacher_relaxed_assignments = _solve_relaxed(
            entries,
            teacher_availability,
            room_type_by_room_id,
            relax_teacher_conflicts=True,
        )
        teacher_reassignment = _teacher_reassignment(teacher_relaxed_assignments)
        if teacher_reassignment:
            recommendations["teacherReassignment"] = teacher_reassignment

    return recommendations