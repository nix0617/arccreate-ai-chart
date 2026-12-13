"""Postprocessor and clean ArcCreate export utilities for generated .aff charts."""

from __future__ import annotations

import copy
import math
import shutil
from pathlib import Path
from typing import Optional

from ..dataset.aff_parser import (
    ARC_COORD_SCALE,
    AffChart,
    AffEventDecoder,
    ArcNote,
    ArcTap,
    HoldNote,
    SceneControlEvent,
    TapNote,
    TimingEvent,
    TimingGroup,
    compute_bpm_at,
    evaluate_arc_position,
    serialize_aff,
)
from ..event import Event
from .aff_validator import expected_fast_ratio_for_rating, fast_16th_threshold_ms


def _x_to_lane(x: float) -> int:
    if x <= 0.125:
        return 1
    if x <= 0.50:
        return 2
    if x <= 0.875:
        return 3
    return 4


def _lane_to_x(lane: int) -> float:
    return (lane - 0.5) * 0.25


def _lane_world_x(lane: int) -> float:
    """True Arcaea 3D judgment-plane lane centers: L1=-0.25, L2=0.25, L3=0.75, L4=1.25."""
    return (lane - 1.5) * 0.50


def _sort_container_items(items: list) -> list:
    timings_part = [it for it in items if isinstance(it, TimingEvent)]
    others = [it for it in items if not isinstance(it, TimingEvent)]

    def _sort_key(it) -> tuple[int, int]:
        if isinstance(it, SceneControlEvent):
            return (it.time, 0)
        if isinstance(it, TapNote):
            return (it.time, 1)
        if isinstance(it, HoldNote):
            return (it.start_time, 2)
        if isinstance(it, ArcNote):
            return (it.start_time, 3 if it.is_solid else 4)
        return (0, 5)

    others.sort(key=_sort_key)
    return timings_part + others


def _effective_end(start_time: int, end_time: int, release_margin_ms: int) -> int:
    if (end_time - start_time) > release_margin_ms:
        return end_time - release_margin_ms
    return end_time


class AffPostprocessor:
    """Converts generated Event sequences into valid, beat-snapped, playable .aff charts."""

    def __init__(
        self,
        *,
        types_first: bool = False,
        time_then_type: bool = True,
        coord_scale: int = ARC_COORD_SCALE,
        snap_to_grid: bool = True,
        snap_tolerance_ms: int = 6,
        max_solid_arc_ms: Optional[int] = 12000,
        max_hold_ms: Optional[int] = 6000,
        max_timinggroups_per_minute: float = 4.0,
        dedupe_arctaps: bool = True,
        fix_ground_arctaps: bool = True,
        clean_holds: bool = True,
        polish_arcs: bool = True,
        max_arc_stitch_gap_ms: int = 65,
        unify_single_arc_colors: bool = True,
        repair_arc_teleports: bool = True,
        fix_arc_tap_collisions: bool = True,
        fix_one_hand_bursts: bool = True,
        optimize_hand_order: bool = True,
        fix_sightread_arc_colors: bool = True,
        audio_active_end_ms: Optional[int] = None,
        target_rating: Optional[float] = None,
        arcaeaify_4k_streams: bool = True,
        allow_fast_jacks: bool = False,
        preserve_cross_hand: bool = False,
        allow_fast_jack_spans: Optional[list[tuple[int, int]]] = None,
        preserve_cross_hand_spans: Optional[list[tuple[int, int]]] = None,
        preserve_fast_stream_spans: Optional[list[tuple[int, int]]] = None,
        enforce_two_finger: bool = True,
        max_fingers: int = 2,
        release_margin_ms: int = 15,
        chord_window_ms: int = 10,
    ) -> None:
        self.decoder = AffEventDecoder(
            types_first=types_first,
            time_then_type=time_then_type,
            coord_scale=coord_scale,
            snap_tolerance_ms=snap_tolerance_ms,
            max_solid_arc_ms=max_solid_arc_ms,
            max_hold_ms=max_hold_ms,
        )
        self.snap_to_grid = snap_to_grid
        self.max_solid_arc_ms = max_solid_arc_ms
        self.max_hold_ms = max_hold_ms
        self.max_timinggroups_per_minute = max_timinggroups_per_minute
        self.dedupe_arctaps = dedupe_arctaps
        self.fix_ground_arctaps = fix_ground_arctaps
        self.clean_holds = clean_holds
        self.polish_arcs = polish_arcs
        self.max_arc_stitch_gap_ms = max(0, int(max_arc_stitch_gap_ms))
        self.unify_single_arc_colors = unify_single_arc_colors
        self.repair_arc_teleports = repair_arc_teleports
        self.fix_arc_tap_collisions = fix_arc_tap_collisions
        self.fix_one_hand_bursts = fix_one_hand_bursts
        self.optimize_hand_order = optimize_hand_order
        self.fix_sightread_arc_colors = fix_sightread_arc_colors
        self.audio_active_end_ms = audio_active_end_ms
        self.target_rating = float(target_rating) if target_rating is not None else None
        self.arcaeaify_4k_streams = arcaeaify_4k_streams
        self.allow_fast_jacks = allow_fast_jacks
        self.preserve_cross_hand = preserve_cross_hand
        self.allow_fast_jack_spans: tuple[tuple[int, int], ...] = (
            tuple((int(s), int(e)) for s, e in allow_fast_jack_spans)
            if allow_fast_jack_spans
            else ()
        )
        self.preserve_cross_hand_spans: tuple[tuple[int, int], ...] = (
            tuple((int(s), int(e)) for s, e in preserve_cross_hand_spans)
            if preserve_cross_hand_spans
            else ()
        )
        self.preserve_fast_stream_spans: tuple[tuple[int, int], ...] = (
            tuple((int(s), int(e)) for s, e in preserve_fast_stream_spans)
            if preserve_fast_stream_spans
            else ()
        )
        self.enforce_two_finger = enforce_two_finger
        self.max_fingers = max(1, int(max_fingers))
        self.release_margin_ms = max(0, int(release_margin_ms))
        self.chord_window_ms = max(0, int(chord_window_ms))

    def _allow_fast_jacks_at(self, t_ms: int) -> bool:
        if self.allow_fast_jacks:
            return True
        return any(s <= t_ms <= e for s, e in self.allow_fast_jack_spans)

    def _preserve_cross_hand_at(self, t_ms: int) -> bool:
        if self.preserve_cross_hand:
            return True
        return any(s <= t_ms <= e for s, e in self.preserve_cross_hand_spans)

    def _preserve_fast_stream_at(self, t_ms: int) -> bool:
        return any(s <= t_ms <= e for s, e in self.preserve_fast_stream_spans)

    def clean_chart(self, chart: AffChart) -> AffChart:
        """Apply AST-level silence-tail, ArcTap, zombie-hold, arc-continuity, collision, 1-hand ergonomics, rating moderation, hand-order, sightread-color, 4K-to-Arcaea, and 2-finger cleanup."""
        chart = copy.deepcopy(chart)
        root_timings = chart.root_timings() or [TimingEvent(0, 150.0, 4.0)]
        chart = self._limit_timinggroups(chart)
        if self.audio_active_end_ms is not None:
            chart.events = self._trim_container_after_audio_end(chart.events, int(self.audio_active_end_ms))
        if self.dedupe_arctaps or self.fix_ground_arctaps:
            chart = self._clean_arctaps(chart)
        if self.clean_holds:
            chart.events = self._clean_container_holds(chart.events)
        if self.polish_arcs:
            chart.events = self._polish_container_arcs(chart.events)
        if self.fix_arc_tap_collisions:
            chart.events = self._fix_container_arctap_arc_overlaps(chart.events)
        if self.enforce_two_finger:
            chart.events = self._enforce_container_two_finger(chart.events)
        if self.fix_one_hand_bursts:
            chart.events = self._clean_container_sub_playable_glitches(chart.events, root_timings)
            chart.events = self._fix_container_one_hand_bursts(chart.events)
        if self.fix_arc_tap_collisions:
            chart.events = self._fix_container_arc_tap_collisions(chart.events)
        if self.target_rating is not None:
            chart.events = self._moderate_container_overcharted_streams(chart.events, root_timings, self.target_rating)
        if self.arcaeaify_4k_streams:
            chart.events = self._arcaeaify_container_4k_streams(chart.events)
        if self.fix_sightread_arc_colors:
            chart.events = self._fix_container_single_arc_sightread_colors(chart.events, root_timings)
        if self.clean_holds:
            chart.events = self._fix_container_hold_to_sky_arc_teleports(chart.events, root_timings)
        if self.optimize_hand_order:
            chart.events = self._optimize_container_hand_order(chart.events, root_timings)
        if self.polish_arcs:
            # Final lightweight same-color stitch pass in case 2-finger pruning left any seam
            chart.events = self._stitch_container_same_color_arcs(chart.events)
        return chart

    def decode(
        self,
        events: list[Event],
        timings: Optional[list[TimingEvent]] = None,
        *,
        audio_offset: int = 0,
        default_bpm: float = 120.0,
    ) -> tuple[AffChart, str]:
        chart = self.decoder.decode(
            events,
            timings=timings,
            audio_offset=audio_offset,
            snap_to_grid=self.snap_to_grid,
            default_bpm=default_bpm,
        )
        chart = self.clean_chart(chart)
        aff_text = serialize_aff(chart)
        return chart, aff_text

    def _trim_container_after_audio_end(self, items: list, active_end_ms: int) -> list:
        """Drop or clip notes generated past the audible end of the song."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        out: list = []
        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._trim_container_after_audio_end(ev.events, active_end_ms)
                out.append(ev)
            elif isinstance(ev, TapNote):
                if ev.time <= active_end_ms:
                    out.append(ev)
            elif isinstance(ev, HoldNote):
                if ev.start_time > active_end_ms:
                    continue
                if ev.end_time > active_end_ms:
                    if (active_end_ms - ev.start_time) >= 30:
                        ev.end_time = active_end_ms
                        out.append(ev)
                    else:
                        out.append(TapNote(time=ev.start_time, lane=ev.lane))
                else:
                    out.append(ev)
            elif isinstance(ev, ArcNote):
                if ev.is_solid:
                    if ev.start_time > active_end_ms:
                        continue
                    if ev.end_time > active_end_ms:
                        nx, ny = evaluate_arc_position(ev, float(active_end_ms))
                        ev.end_time = active_end_ms
                        ev.x_end = round(nx, 2)
                        ev.y_end = round(ny, 2)
                    out.append(ev)
                else:
                    if ev.arctaps:
                        kept_ats = [at for at in ev.arctaps if at.time <= active_end_ms]
                        if kept_ats:
                            ev.arctaps = kept_ats
                            out.append(ev)
                        elif (ev.end_time - ev.start_time) > 2 and ev.start_time <= active_end_ms:
                            ev.arctaps = []
                            ev.end_time = min(ev.end_time, active_end_ms)
                            out.append(ev)
                    elif ev.start_time <= active_end_ms:
                        out.append(ev)
            else:
                out.append(ev)
        return out

    @staticmethod
    def _chain_sightread_preferred_color(
        comp_arcs: list[ArcNote],
        taps: list[TapNote],
        holds: list[HoldNote],
        arctaps: list[tuple[int, float, float]],
        margin: int,
    ) -> Optional[int]:
        """Return preferred sightread color (0=BLUE, 1=RED) for a solo arc chain with opposite-side accompanying notes, else None."""
        if not comp_arcs:
            return None
        diffs: list[float] = []
        note_xs: list[float] = []
        for a in comp_arcs:
            eff_e = _effective_end(a.start_time, a.end_time, margin)
            for tp in taps:
                if (a.start_time - 10) <= tp.time < eff_e:
                    ax, _ = evaluate_arc_position(a, float(tp.time))
                    nx = _lane_to_x(tp.lane)
                    diffs.append(ax - nx)
                    note_xs.append(nx)
            for h in holds:
                if min(a.end_time, h.end_time) - max(a.start_time, h.start_time) > 30:
                    tm = 0.5 * (max(a.start_time, h.start_time) + min(a.end_time, h.end_time))
                    ax, _ = evaluate_arc_position(a, tm)
                    nx = _lane_to_x(h.lane)
                    diffs.append(ax - nx)
                    note_xs.append(nx)
            for t_at, atx, _ in arctaps:
                if (a.start_time - 10) <= t_at < eff_e:
                    ax, _ = evaluate_arc_position(a, float(t_at))
                    diffs.append(ax - atx)
                    note_xs.append(atx)
        if not diffs:
            return None
        x0 = float(comp_arcs[0].x_start)
        mean_note_x = sum(note_xs) / len(note_xs)
        mean_diff = sum(diffs) / len(diffs)
        if x0 >= 0.50 and mean_note_x <= 0.45 and mean_diff >= 0.25:
            return 1  # RED (right hand holds right-starting arc, left hand taps left)
        if x0 <= 0.50 and mean_note_x >= 0.55 and mean_diff <= -0.25:
            return 0  # BLUE (left hand holds left-starting arc, right hand taps right)
        return None

    def _clean_container_arctaps(self, items: list) -> list:
        tap_positions: list[tuple[int, int]] = [
            (it.time, it.lane) for it in items if isinstance(it, TapNote)
        ]
        holds: list[HoldNote] = [it for it in items if isinstance(it, HoldNote)]
        kept_standalone: list[tuple[int, float, float]] = []
        cleaned: list = []

        def lane_busy(t_ms: int, lane: int) -> bool:
            if any(abs(tt - t_ms) <= 15 and ln == lane for tt, ln in tap_positions):
                return True
            return any((h.start_time - 15) <= t_ms <= (h.end_time + 15) and h.lane == lane for h in holds)

        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._clean_container_arctaps(ev.events)
                cleaned.append(ev)
                continue

            is_standalone_arctap = (
                isinstance(ev, ArcNote)
                and ev.is_skyline
                and len(ev.arctaps) == 1
                and (ev.end_time - ev.start_time) <= 2
            )
            if not is_standalone_arctap:
                cleaned.append(ev)
                continue

            at_t = ev.arctaps[0].time
            x = float(ev.x_start)
            y = float(ev.y_start)

            if self.dedupe_arctaps and any(
                abs(kt - at_t) <= 15 and abs(kx - x) < 0.12 and abs(ky - y) < 0.12
                for kt, kx, ky in kept_standalone
            ):
                continue

            if self.fix_ground_arctaps and ev.y_start <= 0.15 and ev.y_end <= 0.15:
                lane = _x_to_lane(x)
                if not lane_busy(at_t, lane):
                    cleaned.append(TapNote(time=at_t, lane=lane))
                    tap_positions.append((at_t, lane))
                    kept_standalone.append((at_t, x, 0.0))
                    continue
                ev.y_start = 1.00
                ev.y_end = 1.00
                y = 1.00

            kept_standalone.append((at_t, x, y))
            cleaned.append(ev)

        timings_part = [it for it in cleaned if isinstance(it, TimingEvent)]
        others = [it for it in cleaned if not isinstance(it, TimingEvent)]

        def _sort_key(it) -> int:
            if isinstance(it, (TapNote, SceneControlEvent)):
                return it.time
            if isinstance(it, (HoldNote, ArcNote)):
                return it.start_time
            return 0

        others.sort(key=_sort_key)
        return timings_part + others

    def _clean_arctaps(self, chart: AffChart) -> AffChart:
        chart.events = self._clean_container_arctaps(chart.events)
        return chart

    def _clean_container_holds(self, items: list) -> list:
        """Repair unclosed/overlong zombie holds, same-lane tap overlaps, and same-lane hold overlaps."""
        margin = self.release_margin_ms
        others: list = []
        raw_taps: list[TapNote] = []
        raw_holds: list[HoldNote] = []

        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._clean_container_holds(ev.events)
                others.append(ev)
            elif isinstance(ev, TapNote):
                raw_taps.append(ev)
            elif isinstance(ev, HoldNote):
                raw_holds.append(ev)
            else:
                others.append(ev)

        # Deduplicate ground taps on the same lane within margin
        raw_taps.sort(key=lambda tp: (tp.time, tp.lane))
        taps: list[TapNote] = []
        last_tap_by_lane: dict[int, int] = {}
        for tp in raw_taps:
            prev_t = last_tap_by_lane.get(tp.lane)
            if prev_t is not None and (tp.time - prev_t) <= margin:
                continue
            taps.append(tp)
            last_tap_by_lane[tp.lane] = tp.time

        taps_by_lane: dict[int, list[int]] = {}
        for tp in taps:
            taps_by_lane.setdefault(tp.lane, []).append(tp.time)

        raw_holds.sort(key=lambda h: (h.start_time, h.lane, h.end_time))
        repaired_holds: list[HoldNote] = []
        extra_taps: list[TapNote] = []

        for h in raw_holds:
            dur = h.end_time - h.start_time
            if dur <= 0:
                extra_taps.append(TapNote(time=h.start_time, lane=h.lane))
                continue

            inside_taps = [
                tt
                for tt in taps_by_lane.get(h.lane, ())
                if (h.start_time + margin) < tt < (h.end_time - margin)
            ]

            if self.max_hold_ms is not None and dur > self.max_hold_ms:
                if inside_taps:
                    # Unclosed zombie hold bridging across subsequent taps on the same lane
                    extra_taps.append(TapNote(time=h.start_time, lane=h.lane))
                else:
                    repaired_holds.append(
                        HoldNote(start_time=h.start_time, end_time=h.start_time + self.max_hold_ms, lane=h.lane)
                    )
            elif inside_taps:
                if len(inside_taps) >= 2 or dur > 2000:
                    # Preserve the musical same-lane tap stream by degrading the unclosed hold head to a tap
                    extra_taps.append(TapNote(time=h.start_time, lane=h.lane))
                else:
                    first_tap = inside_taps[0]
                    if (first_tap - h.start_time) >= 150:
                        repaired_holds.append(
                            HoldNote(start_time=h.start_time, end_time=first_tap - 40, lane=h.lane)
                        )
                    else:
                        extra_taps.append(TapNote(time=h.start_time, lane=h.lane))
            else:
                repaired_holds.append(HoldNote(start_time=h.start_time, end_time=h.end_time, lane=h.lane))

        # Eliminate any overlapping holds on the same lane
        holds_by_lane: dict[int, list[HoldNote]] = {}
        for h in repaired_holds:
            holds_by_lane.setdefault(h.lane, []).append(h)

        kept_holds: list[HoldNote] = []
        for lane, lh in holds_by_lane.items():
            lh.sort(key=lambda x: (x.start_time, x.end_time))
            lane_kept: list[HoldNote] = []
            for cur in lh:
                if lane_kept and lane_kept[-1].end_time > cur.start_time - 10:
                    prev = lane_kept[-1]
                    trimmed_end = cur.start_time - max(15, margin)
                    if (trimmed_end - prev.start_time) >= 40:
                        prev.end_time = trimmed_end
                    else:
                        lane_kept.pop()
                        extra_taps.append(TapNote(time=prev.start_time, lane=lane))
                lane_kept.append(cur)
            kept_holds.extend(lane_kept)

        # Merge taps + degraded hold heads, deduplicate, and remove any tap overlapping a kept hold on its lane
        all_taps = sorted(taps + extra_taps, key=lambda tp: (tp.time, tp.lane))
        kept_taps: list[TapNote] = []
        last_kept_by_lane: dict[int, int] = {}
        kept_holds_by_lane: dict[int, list[HoldNote]] = {}
        for h in kept_holds:
            kept_holds_by_lane.setdefault(h.lane, []).append(h)

        for tp in all_taps:
            prev_t = last_kept_by_lane.get(tp.lane)
            if prev_t is not None and (tp.time - prev_t) <= margin:
                continue
            blocked = any(
                (h.start_time - margin) <= tp.time < _effective_end(h.start_time, h.end_time, margin)
                for h in kept_holds_by_lane.get(tp.lane, ())
            )
            if blocked:
                continue
            kept_taps.append(tp)
            last_kept_by_lane[tp.lane] = tp.time

        return _sort_container_items(others + kept_taps + kept_holds)

    @staticmethod
    def _arcs_overlap(a: ArcNote, b: ArcNote, margin: int = 15) -> bool:
        if a.end_time <= a.start_time or b.end_time <= b.start_time:
            return False
        return a.start_time < (b.end_time - margin) and b.start_time < (a.end_time - margin)

    @staticmethod
    def _hand_side_cost(arcs: list[ArcNote], flip_set: set[int]) -> float:
        """Lower is better: prefers blue (0) on left x<=0.5 and red (1) on right x>=0.5."""
        cost = 0.0
        for idx in flip_set:
            a = arcs[idx]
            c = 1 - a.color if a.color in (0, 1) else a.color
            mx = 0.5 * (a.x_start + a.x_end)
            w = max(0.05, (a.end_time - a.start_time) / 1000.0)
            if c == 0 and mx > 0.5:
                cost += w * (mx - 0.5)
            elif c == 1 and mx < 0.5:
                cost += w * (0.5 - mx)
        return cost

    def _unify_solid_arc_colors(self, solid: list[ArcNote], max_gap_ms: int, pos_tol: float = 0.22) -> None:
        """Eliminate mid-ribbon red<->blue color switches on single arcs and single-to-dual branch points."""
        if len(solid) < 2:
            return
        margin = self.release_margin_ms
        gap_lim = max(max_gap_ms, 85)

        def _geom_link(a: ArcNote, b: ArcNote, glim: int = gap_lim) -> bool:
            dt = b.start_time - a.end_time
            if dt < -20 or dt > glim:
                return False
            return math.hypot(b.x_start - a.x_end, b.y_start - a.y_end) <= pos_tol

        def _can_flip(indices: set[int]) -> bool:
            for idx in indices:
                a = solid[idx]
                if a.color not in (0, 1):
                    return False
                new_c = 1 - a.color
                for j, other in enumerate(solid):
                    if j == idx:
                        continue
                    other_c = (1 - other.color) if (j in indices and other.color in (0, 1)) else other.color
                    if other_c == new_c and self._arcs_overlap(a, other, margin):
                        return False
            return True

        def _collect_directional_component(seeds: set[int], direction: int) -> set[int]:
            """Expand over temporal overlaps + geometric continuations strictly forward (+1) or backward (-1)."""
            comp: set[int] = set(seeds)
            stack = list(seeds)
            while stack:
                u = stack.pop()
                au = solid[u]
                for v, av in enumerate(solid):
                    if v in comp or av.color not in (0, 1):
                        continue
                    if self._arcs_overlap(au, av, margin):
                        comp.add(v)
                        stack.append(v)
                    elif direction > 0 and _geom_link(au, av):
                        comp.add(v)
                        stack.append(v)
                    elif direction < 0 and _geom_link(av, au):
                        comp.add(v)
                        stack.append(v)
            return comp

        seen_states: set[tuple[int, ...]] = set()
        solid.sort(key=lambda a: (a.start_time, a.end_time, a.color))
        max_iters = max(8, len(solid))
        for _ in range(max_iters):
            state_key = tuple(a.color for a in solid)
            if state_key in seen_states:
                break
            seen_states.add(state_key)
            changed = False
            n = len(solid)
            for i in range(n):
                a = solid[i]
                if a.color not in (0, 1) or a.end_time <= a.start_time:
                    continue
                # Find incoming arcs converging to the same endpoint at a.end_time (skip true dual-arc X-crosses)
                co_incoming = [
                    k for k in range(n)
                    if k != i
                    and solid[k].color in (0, 1)
                    and solid[k].color != a.color
                    and abs(solid[k].end_time - a.end_time) <= 35
                    and math.hypot(solid[k].x_end - a.x_end, solid[k].y_end - a.y_end) <= 0.18
                ]
                if co_incoming:
                    continue

                # Outgoing arcs starting right at (a.x_end, a.y_end) right after a.end_time
                out_same_pos = [
                    j for j in range(i + 1, n)
                    if solid[j].color in (0, 1)
                    and solid[j].end_time > solid[j].start_time
                    and _geom_link(a, solid[j])
                ]
                if not out_same_pos:
                    continue
                # Keep if an outgoing arc of the SAME color already continues cleanly from (a.x_end, a.y_end)
                if any(solid[j].color == a.color for j in out_same_pos):
                    continue

                # Pick earliest matching opposite-color continuation
                j_match = min(out_same_pos, key=lambda j: (solid[j].start_time - a.end_time, j))
                b = solid[j_match]
                # Skip if b already continues cleanly from an earlier arc of b's own color
                b_has_own_prev = any(
                    k != j_match and k != i and solid[k].color == b.color and _geom_link(solid[k], b)
                    for k in range(n)
                )
                if b_has_own_prev:
                    continue

                # Candidate 1: flip b's forward connected component so b adopts a's color
                fwd_comp = _collect_directional_component({j_match}, +1)
                fwd_ok = (i not in fwd_comp) and _can_flip(fwd_comp)

                # Candidate 2: flip a's backward connected prefix so a adopts b's color
                bwd_comp = _collect_directional_component({i}, -1)
                bwd_ok = (j_match not in bwd_comp) and _can_flip(bwd_comp)

                if not fwd_ok and not bwd_ok:
                    continue

                if fwd_ok and bwd_ok:
                    # Prefer keeping the flip ergonomic (blue left, red right) and smaller
                    fwd_cost = (self._hand_side_cost(solid, fwd_comp) + 0.02 * len(fwd_comp))
                    bwd_cost = (self._hand_side_cost(solid, bwd_comp) + 0.02 * len(bwd_comp))
                    # Avoid flipping into an adjacent opposite-color upstream/downstream seam unnecessarily
                    chosen = bwd_comp if bwd_cost < fwd_cost else fwd_comp
                else:
                    chosen = fwd_comp if fwd_ok else bwd_comp

                new_state = tuple((1 - solid[idx].color) if idx in chosen else solid[idx].color for idx in range(n))
                if new_state in seen_states:
                    continue
                for idx in chosen:
                    solid[idx].color = 1 - solid[idx].color
                if b.start_time < a.end_time and (a.end_time - b.start_time) <= 20 and b.start_time > a.start_time:
                    a.end_time = b.start_time
                changed = True
                break
            if not changed:
                break

    def _stitch_same_color_list(
        self,
        solid: list[ArcNote],
        other_items: list,
        max_gap_ms: int,
        pos_tol: float = 0.12,
    ) -> list[ArcNote]:
        """Close tiny quantization time gaps (1..max_gap_ms) & merge adjacent stationary straight segments."""
        if len(solid) < 2:
            return solid

        instant_times = sorted(
            [it.time for it in other_items if isinstance(it, TapNote)]
            + [at.time for it in other_items if isinstance(it, ArcNote) and not it.is_solid for at in it.arctaps]
        )
        holds = [it for it in other_items if isinstance(it, HoldNote) and it.end_time > it.start_time]

        def _gap_blocks_instant(c: int, t_a: int, t_b: int) -> bool:
            if not self.enforce_two_finger:
                return False
            for ti in instant_times:
                if t_a <= ti < t_b:
                    other_arcs = {
                        o.color for o in solid
                        if o.color != c and o.end_time > o.start_time and o.start_time <= ti < o.end_time - self.release_margin_ms
                    }
                    other_holds = sum(
                        1 for h in holds if h.start_time <= ti < h.end_time - self.release_margin_ms
                    )
                    if len(other_arcs) + other_holds >= (self.max_fingers - 1):
                        return True
            return False

        by_color: dict[int, list[ArcNote]] = {}
        slams: list[ArcNote] = []
        for a in solid:
            if a.end_time <= a.start_time:
                slams.append(a)
            else:
                by_color.setdefault(a.color, []).append(a)

        out: list[ArcNote] = list(slams)
        for c, group in by_color.items():
            group.sort(key=lambda a: (a.start_time, a.end_time))
            merged: list[ArcNote] = []
            for cur in group:
                if merged:
                    prev = merged[-1]
                    dt = cur.start_time - prev.end_time
                    dist = math.hypot(cur.x_start - prev.x_end, cur.y_start - prev.y_end)
                    if 0 <= dt <= max_gap_ms and dist <= pos_tol:
                        if dt == 0 or not _gap_blocks_instant(c, prev.end_time, cur.start_time):
                            prev.end_time = cur.start_time
                            if dist > 0.0:
                                cur.x_start = prev.x_end
                                cur.y_start = prev.y_end
                    # Merge adjacent stationary collinear straight segments into one clean arc
                    if (
                        cur.start_time == prev.end_time
                        and prev.easing == "s"
                        and cur.easing == "s"
                        and abs(prev.x_start - prev.x_end) <= 1e-4
                        and abs(prev.y_start - prev.y_end) <= 1e-4
                        and abs(cur.x_start - prev.x_end) <= 1e-4
                        and abs(cur.y_start - prev.y_end) <= 1e-4
                        and abs(cur.x_end - cur.x_start) <= 1e-4
                        and abs(cur.y_end - cur.y_start) <= 1e-4
                        and (self.max_solid_arc_ms is None or (cur.end_time - prev.start_time) <= self.max_solid_arc_ms)
                    ):
                        prev.end_time = cur.end_time
                        continue
                merged.append(cur)
            out.extend(merged)
        return out

    def _repair_same_color_teleports_list(self, solid: list[ArcNote], other_items: list) -> list[ArcNote]:
        """Connect accidental 0-25ms same-color arc teleports (unbridged by 0-ms slams) and smooth micro-wiggle jitter."""
        if len(solid) < 2:
            return solid

        instant_times = sorted(
            [it.time for it in other_items if isinstance(it, TapNote)]
            + [at.time for it in other_items if isinstance(it, ArcNote) and not it.is_solid for at in it.arctaps]
        )
        holds = [it for it in other_items if isinstance(it, HoldNote) and it.end_time > it.start_time]
        slams = [a for a in solid if a.end_time <= a.start_time]
        sust = [a for a in solid if a.end_time > a.start_time]
        if len(sust) < 2:
            return solid

        def _gap_blocks_instant(c: int, t_a: int, t_b: int) -> bool:
            if not self.enforce_two_finger or t_b <= t_a:
                return False
            for ti in instant_times:
                if t_a <= ti < t_b:
                    other_arcs = {
                        o.color for o in sust
                        if o.color != c and o.start_time <= ti < o.end_time - self.release_margin_ms
                    }
                    other_holds = sum(1 for h in holds if h.start_time <= ti < h.end_time - self.release_margin_ms)
                    if len(other_arcs) + other_holds >= (self.max_fingers - 1):
                        return True
            return False

        by_color: dict[int, list[ArcNote]] = {}
        for a in sust:
            by_color.setdefault(a.color, []).append(a)

        for c, group in by_color.items():
            group.sort(key=lambda a: (a.start_time, a.end_time))
            for i in range(1, len(group)):
                prev, cur = group[i - 1], group[i]
                dt = cur.start_time - prev.end_time
                if dt < -5 or dt > 25:
                    continue
                dist = math.hypot(cur.x_start - prev.x_end, cur.y_start - prev.y_end)
                if dist <= 0.12:
                    continue
                bridged = any(
                    s.color == c
                    and abs(s.start_time - prev.end_time) <= 25
                    and math.hypot(s.x_start - prev.x_end, s.y_start - prev.y_end) <= 0.15
                    and math.hypot(s.x_end - cur.x_start, s.y_end - cur.y_start) <= 0.15
                    for s in slams
                )
                if bridged:
                    continue

                prev_has_slam = any(
                    s.color == c
                    and abs(s.start_time - prev.end_time) <= 25
                    and math.hypot(s.x_start - prev.x_end, s.y_start - prev.y_end) <= 0.15
                    for s in slams
                )
                cur_collapses = math.hypot(cur.x_end - prev.x_end, cur.y_end - prev.y_end) <= 0.04
                prev_stays = math.hypot(cur.x_start - prev.x_start, cur.y_start - prev.y_start) > 0.04
                if cur_collapses and prev_stays and not prev_has_slam:
                    prev.x_end = cur.x_start
                    prev.y_end = cur.y_start
                else:
                    cur.x_start = prev.x_end
                    cur.y_start = prev.y_end
                if 0 < dt <= 25 and not _gap_blocks_instant(c, prev.end_time, cur.start_time):
                    prev.end_time = cur.start_time

            # Gently smooth high-frequency wiggly micro-reversal chains (no net progress, >=2 reversals)
            idx = 0
            while idx < len(group):
                chain = [group[idx]]
                j = idx + 1
                while j < len(group):
                    pa, ca = chain[-1], group[j]
                    if (
                        abs(ca.start_time - pa.end_time) <= 25
                        and math.hypot(ca.x_start - pa.x_end, ca.y_start - pa.y_end) <= 0.10
                        and (ca.end_time - ca.start_time) <= 260
                    ):
                        chain.append(ca)
                        j += 1
                    else:
                        break
                if len(chain) >= 3 and all((a.end_time - a.start_time) <= 260 for a in chain):
                    reversals = sum(
                        1
                        for k in range(1, len(chain))
                        if (chain[k - 1].x_end - chain[k - 1].x_start) * (chain[k].x_end - chain[k].x_start) < -1e-4
                    )
                    net_disp = math.hypot(chain[-1].x_end - chain[0].x_start, chain[-1].y_end - chain[0].y_start)
                    if reversals >= 2 and net_disp < 0.25:
                        pts = [(float(chain[0].x_start), float(chain[0].y_start))] + [
                            (float(a.x_end), float(a.y_end)) for a in chain
                        ]
                        m_pts = len(pts)
                        for _ in range(2):
                            nxt = list(pts)
                            for p_i in range(1, m_pts - 1):
                                nxt[p_i] = (
                                    0.25 * pts[p_i - 1][0] + 0.50 * pts[p_i][0] + 0.25 * pts[p_i + 1][0],
                                    0.25 * pts[p_i - 1][1] + 0.50 * pts[p_i][1] + 0.25 * pts[p_i + 1][1],
                                )
                            pts = nxt
                        # If fast oscillation still reverses >= 2 times inside low net_disp, straighten interior toward line
                        rem_rev = sum(
                            1
                            for k in range(1, len(pts) - 1)
                            if (pts[k][0] - pts[k - 1][0]) * (pts[k + 1][0] - pts[k][0]) < -1e-4
                        )
                        if rem_rev >= 2:
                            for p_i in range(1, m_pts - 1):
                                frac = p_i / float(m_pts - 1)
                                lx = pts[0][0] + frac * (pts[-1][0] - pts[0][0])
                                ly = pts[0][1] + frac * (pts[-1][1] - pts[0][1])
                                pts[p_i] = (0.35 * pts[p_i][0] + 0.65 * lx, 0.35 * pts[p_i][1] + 0.65 * ly)
                        for p_i in range(1, m_pts - 1):
                            pts[p_i] = (round(pts[p_i][0], 2), round(pts[p_i][1], 2))
                        for k, a in enumerate(chain):
                            a.x_start, a.y_start = pts[k][0], pts[k][1]
                            a.x_end, a.y_end = pts[k + 1][0], pts[k + 1][1]
                            if a.easing != "s":
                                a.easing = "b"
                idx = max(j, idx + 1)

        return list(slams) + sust

    def _polish_container_arcs(self, items: list) -> list:
        """Remove empty void traces, detached 0-ms slams, orphan micro-dot arcs, unify single-arc color switches, and stitch same-color micro-gaps."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        others: list = []
        solid: list[ArcNote] = []
        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._polish_container_arcs(ev.events)
                others.append(ev)
            elif isinstance(ev, ArcNote):
                if ev.is_solid:
                    if ev.color not in (0, 1):
                        mx = 0.5 * (ev.x_start + ev.x_end)
                        ev.color = 0 if mx <= 0.50 else 1
                    solid.append(ev)
                elif ev.arctaps:
                    others.append(ev)
                # Drop empty void skyline traces (zero combo, zero PM impact -> stray visual mystery arcs)
            else:
                others.append(ev)

        if not solid:
            return _sort_container_items(others)

        # 1. Clean 0-ms slams (collapse stacked spam bursts >=2 within <=40ms; require same-color attachment & disp > 0.05)
        #    and drop isolated stationary micro-dot arcs (<= 40ms, disp <= 0.05)
        sust_solid = [a for a in solid if a.end_time > a.start_time]
        slams_raw = [a for a in solid if a.end_time <= a.start_time]
        kept_slams: list[ArcNote] = []
        for c_sl in (0, 1):
            c_slams = sorted([a for a in slams_raw if a.color == c_sl], key=lambda a: a.start_time)
            ci = 0
            while ci < len(c_slams):
                cj = ci + 1
                while cj < len(c_slams) and (c_slams[cj].start_time - c_slams[cj - 1].start_time) <= 40:
                    cj += 1
                cluster = c_slams[ci:cj]
                if len(cluster) >= 2:
                    # Runaway stacked 0-ms slam burst (e.g. 20-60 chained slams at same/near timestamp):
                    # keep at most ONE clean slam ONLY if it bridges a real same-color sustained-arc teleport (>0.15)
                    t_lo, t_hi = cluster[0].start_time, cluster[-1].start_time
                    up_same = [
                        o for o in sust_solid
                        if o.color == c_sl and abs(t_lo - o.end_time) <= 25
                    ]
                    dn_same = [
                        o for o in sust_solid
                        if o.color == c_sl and abs(o.start_time - t_hi) <= 25
                    ]
                    if up_same and dn_same:
                        o_up = up_same[-1]
                        o_dn = dn_same[0]
                        if math.hypot(o_dn.x_start - o_up.x_end, o_dn.y_start - o_up.y_end) > 0.15:
                            kept_slams.append(
                                ArcNote(
                                    start_time=o_up.end_time,
                                    end_time=o_up.end_time,
                                    x_start=o_up.x_end,
                                    x_end=o_dn.x_start,
                                    easing="s",
                                    y_start=o_up.y_end,
                                    y_end=o_dn.y_start,
                                    color=c_sl,
                                    sfx="none",
                                    arc_type="false",
                                )
                            )
                else:
                    a_sl = cluster[0]
                    disp_sl = math.hypot(a_sl.x_end - a_sl.x_start, a_sl.y_end - a_sl.y_start)
                    if disp_sl > 0.05:
                        attached_same_color = any(
                            o.color == a_sl.color
                            and (
                                (abs(a_sl.start_time - o.end_time) <= 25 and math.hypot(a_sl.x_start - o.x_end, a_sl.y_start - o.y_end) <= 0.18)
                                or (abs(a_sl.start_time - o.start_time) <= 25 and math.hypot(a_sl.x_end - o.x_start, a_sl.y_end - o.y_start) <= 0.18)
                            )
                            for o in sust_solid
                        )
                        if attached_same_color:
                            kept_slams.append(a_sl)
                ci = cj

        filtered_solid: list[ArcNote] = list(kept_slams)
        for i, a in enumerate(sust_solid):
            dur = a.end_time - a.start_time
            disp = math.hypot(a.x_end - a.x_start, a.y_end - a.y_start)
            if 0 < dur <= 40 and disp <= 0.05:
                connected = any(
                    j != i
                    and (
                        (-5 <= a.start_time - o.end_time <= 65 and math.hypot(a.x_start - o.x_end, a.y_start - o.y_end) <= 0.15)
                        or (-5 <= o.start_time - a.end_time <= 65 and math.hypot(o.x_start - a.x_end, o.y_start - a.y_end) <= 0.15)
                    )
                    for j, o in enumerate(sust_solid)
                )
                if not connected:
                    continue
            filtered_solid.append(a)

        # 2. Unify single-arc mid-stream color switches (and single-to-dual branch color swaps)
        if self.unify_single_arc_colors:
            self._unify_solid_arc_colors(filtered_solid, self.max_arc_stitch_gap_ms)

        # 2b. Repair accidental 0-25ms arc teleports & smooth wiggly micro-jitter chains
        if self.repair_arc_teleports:
            filtered_solid = self._repair_same_color_teleports_list(filtered_solid, others)

        # 3. Stitch same-color quantization micro-gaps and merge glued stationary segments
        if self.max_arc_stitch_gap_ms > 0:
            filtered_solid = self._stitch_same_color_list(filtered_solid, others, self.max_arc_stitch_gap_ms)

        return _sort_container_items(others + filtered_solid)

    def _stitch_container_same_color_arcs(self, items: list) -> list:
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items) or self.max_arc_stitch_gap_ms <= 0:
            return items
        others: list = []
        solid: list[ArcNote] = []
        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._stitch_container_same_color_arcs(ev.events)
                others.append(ev)
            elif isinstance(ev, ArcNote) and ev.is_solid:
                solid.append(ev)
            else:
                others.append(ev)
        if len(solid) < 2:
            return items
        if self.unify_single_arc_colors:
            self._unify_solid_arc_colors(solid, self.max_arc_stitch_gap_ms)
        if self.repair_arc_teleports:
            solid = self._repair_same_color_teleports_list(solid, others)
        solid = self._stitch_same_color_list(solid, others, self.max_arc_stitch_gap_ms)
        return _sort_container_items(others + solid)

    def _fix_container_arc_tap_collisions(self, items: list) -> list:
        """Remove cross-hand low-sweep corner traps (e.g. blue arc R->bottom-L + lane 1 tap) and relocate taps colliding with low arcs."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        margin = self.release_margin_ms
        chord_win = self.chord_window_ms
        others: list = []
        taps: list[TapNote] = []
        holds: list[HoldNote] = []
        solid_arcs: list[ArcNote] = []

        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._fix_container_arc_tap_collisions(ev.events)
                others.append(ev)
            elif isinstance(ev, TapNote):
                taps.append(ev)
            elif isinstance(ev, HoldNote):
                holds.append(ev)
                others.append(ev)
            elif isinstance(ev, ArcNote) and ev.is_solid and ev.end_time > ev.start_time:
                solid_arcs.append(ev)
                others.append(ev)
            else:
                others.append(ev)

        if not taps or not solid_arcs:
            return items

        taps.sort(key=lambda tp: (tp.time, tp.lane))
        kept_taps: list[TapNote] = []

        for idx, tp in enumerate(taps):
            if tp.lane not in (1, 2, 3, 4):
                kept_taps.append(tp)
                continue
            act_arcs = [
                a for a in solid_arcs
                if (a.start_time - chord_win) <= tp.time <= (a.end_time + margin)
            ]
            if not act_arcs:
                kept_taps.append(tp)
                continue

            tx = _lane_world_x(tp.lane)
            arc_evals: list[tuple[ArcNote, float, float]] = []
            has_sweep_trap = False
            colliding_a: Optional[ArcNote] = None
            colliding_ax = 0.0
            colliding_ay = 1.0
            best_dx = 999.0
            for a in act_arcs:
                t_eval = float(min(a.end_time, max(a.start_time, tp.time)))
                ax, ay = evaluate_arc_position(a, t_eval)
                arc_evals.append((a, ax, ay))
                # 1. Cross-hand inward low sweep trap:
                #    Blue (left hand) starting on far right sweeping low to far left while a corner lane-1 tap requires right hand underneath
                #    (and mirrored for Red right hand sweeping far left -> far right with a lane-4 tap).
                if (
                    (a.color == 0 and a.x_start >= 0.70 and a.x_end <= 0.30 and min(a.y_start, a.y_end, ay) <= 0.40 and tp.lane == 1)
                    or (a.color == 1 and a.x_start <= 0.30 and a.x_end >= 0.70 and min(a.y_start, a.y_end, ay) <= 0.40 and tp.lane == 4)
                ):
                    has_sweep_trap = True
                    break
                # 2. Direct low-arc spatial collision: tap directly beneath an active low solid arc (y <= 0.45)
                if ay <= 0.45 and abs(ax - tx) <= 0.26 and abs(ax - tx) < best_dx:
                    best_dx = abs(ax - tx)
                    colliding_a = a
                    colliding_ax = ax
                    colliding_ay = ay

            if has_sweep_trap:
                continue

            if colliding_a is not None:
                a = colliding_a
                ax, ay = colliding_ax, colliding_ay
                busy_lanes = {
                    h.lane for h in holds
                    if (h.start_time - chord_win) <= tp.time < _effective_end(h.start_time, h.end_time, margin)
                }
                for kt in kept_taps:
                    if abs(kt.time - tp.time) <= chord_win:
                        busy_lanes.add(kt.lane)
                for j in range(idx + 1, len(taps)):
                    if (taps[j].time - tp.time) > chord_win:
                        break
                    busy_lanes.add(taps[j].lane)

                t_look = float(min(a.end_time, tp.time + 150))
                ax_look, _ = evaluate_arc_position(a, t_look)
                # Prefer natural opposite hand side (blue=left hand -> free right lanes 4,3; red=right hand -> free left lanes 1,2)
                if ax <= 0.50:
                    pref = (4, 3, 2, 1) if a.color == 0 else (3, 4, 2, 1)
                else:
                    pref = (1, 2, 3, 4) if a.color == 1 else (2, 1, 3, 4)

                prev_lane = kept_taps[-1].lane if (kept_taps and 15 < (tp.time - kept_taps[-1].time) <= 185) else None
                safe = [
                    ln for ln in pref
                    if ln not in busy_lanes
                    and all(
                        abs(_lane_world_x(ln) - oax) >= 0.45
                        for _, oax, oay in arc_evals
                        if oay <= 0.45
                    )
                    and not any(
                        (oa.color == 0 and oa.x_start >= 0.70 and oa.x_end <= 0.30 and min(oa.y_start, oa.y_end, oay) <= 0.40 and ln == 1)
                        or (oa.color == 1 and oa.x_start <= 0.30 and oa.x_end >= 0.70 and min(oa.y_start, oa.y_end, oay) <= 0.40 and ln == 4)
                        for oa, _, oay in arc_evals
                    )
                ]
                if not safe:
                    # Drop impossible overlapping ground tap when no lane has clear horizontal clearance
                    continue
                # Score safe lanes: avoid fast same-lane jack, maximize clearance from both current & upcoming arc pos
                best_ln = max(
                    safe,
                    key=lambda ln: (
                        0 if (prev_lane is not None and ln == prev_lane) else 1,
                        round(min(abs(_lane_world_x(ln) - ax), abs(_lane_world_x(ln) - ax_look)), 2),
                        -pref.index(ln),
                    ),
                )
                tp.lane = best_ln

            kept_taps.append(tp)

        return _sort_container_items(others + kept_taps)

    def _fix_container_arctap_arc_overlaps(self, items: list) -> list:
        """Remove ArcTaps visually/physically covering a solid arc's tail, head, or active body (e.g. tail overlap)."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        for ev in items:
            if isinstance(ev, TimingGroup) and not ev.is_noinput:
                ev.events = self._fix_container_arctap_arc_overlaps(ev.events)

        solid_arcs = [ev for ev in items if isinstance(ev, ArcNote) and ev.is_solid and ev.end_time > ev.start_time]
        if not solid_arcs:
            return items

        out: list = []
        for ev in items:
            if not (isinstance(ev, ArcNote) and not ev.is_solid and ev.arctaps):
                out.append(ev)
                continue

            kept_ats: list[ArcTap] = []
            for at in ev.arctaps:
                ax, ay = evaluate_arc_position(ev, float(at.time))
                overlaps = False
                for sa in solid_arcs:
                    if abs(at.time - sa.end_time) <= 35 and math.hypot(ax - sa.x_end, ay - sa.y_end) <= 0.22:
                        overlaps = True
                        break
                    if abs(at.time - sa.start_time) <= 35 and math.hypot(ax - sa.x_start, ay - sa.y_start) <= 0.20:
                        overlaps = True
                        break
                    if sa.start_time < at.time < sa.end_time:
                        sx, sy = evaluate_arc_position(sa, float(at.time))
                        if math.hypot(ax - sx, ay - sy) <= 0.20:
                            overlaps = True
                            break
                if not overlaps:
                    kept_ats.append(at)

            if kept_ats:
                ev.arctaps = kept_ats
                out.append(ev)
            # Drop now-empty void traces so no stray zero-PM floating trace remains

        return out

    def _optimize_container_hand_order(self, items: list, root_timings: list[TimingEvent]) -> list:
        """Optimize 2-finger L/R alternating flow in fast 16th/24th streams, break 3-lane keyboard rolls, and align outgoing single-arc color."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        local_timings = sorted([ev for ev in items if isinstance(ev, TimingEvent)], key=lambda x: x.time)
        timings = local_timings if local_timings else root_timings
        margin = self.release_margin_ms
        chord_win = self.chord_window_ms

        for ev in items:
            if isinstance(ev, TimingGroup) and not ev.is_noinput:
                ev.events = self._optimize_container_hand_order(ev.events, timings)

        taps = [ev for ev in items if isinstance(ev, TapNote)]
        holds = [ev for ev in items if isinstance(ev, HoldNote) and ev.end_time > ev.start_time]
        solid_arcs = sorted(
            [ev for ev in items if isinstance(ev, ArcNote) and ev.is_solid and ev.end_time > ev.start_time],
            key=lambda a: (a.start_time, a.end_time, a.color),
        )
        # Include all ArcTaps (mark whether standalone 1-2ms trace so its X can be safely adjusted)
        arctap_entries: list[tuple[int, float, bool, ArcNote]] = []
        arctap_triples: list[tuple[int, float, float]] = []
        for ev in items:
            if isinstance(ev, ArcNote) and not ev.is_solid and ev.arctaps:
                is_standalone = len(ev.arctaps) == 1 and (ev.end_time - ev.start_time) <= 2
                for at in ev.arctaps:
                    ax, ay = evaluate_arc_position(ev, float(at.time))
                    arctap_entries.append((at.time, float(ax), is_standalone, ev))
                    arctap_triples.append((at.time, float(ax), float(ay)))

        if len(taps) + len(arctap_entries) < 2:
            return items

        def _fast_dt_at(t_ms: int) -> int:
            bpm = abs(compute_bpm_at(timings, t_ms))
            if bpm < 30.0:
                bpm = 150.0
            # Strictly covers 16th (0.25 beat) & 24th (0.167 beat) notes while excluding 8th notes (0.50 beat)
            return int(max(80, min(118, round((60000.0 / bpm) * 0.38))))

        # Build unified timeline of instant notes: {"t", "kind", "obj", "movable"}
        inst: list[dict] = []
        for tp in taps:
            inst.append({"t": tp.time, "kind": "tap", "obj": tp, "movable": tp.lane in (1, 2, 3, 4)})
        for t_at, ax, is_sa, tr in arctap_entries:
            inst.append({"t": t_at, "kind": "at", "obj": tr, "x": ax, "movable": is_sa})
        inst.sort(key=lambda d: (d["t"], 0 if d["kind"] == "tap" else 1))

        def _get_x(node: dict) -> float:
            if node["kind"] == "tap":
                return _lane_to_x(node["obj"].lane)
            return float(node["obj"].x_start) if node["movable"] else float(node["x"])

        def _set_at_x(node: dict, new_x: float) -> None:
            nx = round(max(0.0, min(1.0, float(new_x))), 2)
            node["obj"].x_start = nx
            node["obj"].x_end = nx
            node["x"] = nx

        def _is_chord_or_sustained(idx: int) -> bool:
            t = inst[idx]["t"]
            if idx > 0 and (t - inst[idx - 1]["t"]) <= chord_win:
                return True
            if idx + 1 < len(inst) and (inst[idx + 1]["t"] - t) <= chord_win:
                return True
            if any((a.start_time - chord_win) <= t < _effective_end(a.start_time, a.end_time, margin) for a in solid_arcs):
                return True
            if any((h.start_time - chord_win) <= t < _effective_end(h.start_time, h.end_time, margin) for h in holds):
                return True
            return False

        # Partition into contiguous non-chord, non-sustained fast alternating streams
        streams: list[list[dict]] = []
        cur_stream: list[dict] = []
        for idx, node in enumerate(inst):
            if _is_chord_or_sustained(idx):
                if len(cur_stream) >= 2:
                    streams.append(cur_stream)
                cur_stream = []
                continue
            if cur_stream:
                dt = node["t"] - cur_stream[-1]["t"]
                if 15 < dt <= _fast_dt_at(node["t"]):
                    cur_stream.append(node)
                else:
                    if len(cur_stream) >= 2:
                        streams.append(cur_stream)
                    cur_stream = [node]
            else:
                cur_stream = [node]
        if len(cur_stream) >= 2:
            streams.append(cur_stream)

        # Helper to safely flip a forward solid-arc component's color (0 <-> 1)
        def _try_flip_outgoing_arc(arc_idx: int, desired_color: int) -> bool:
            a0 = solid_arcs[arc_idx]
            if a0.color not in (0, 1) or a0.color == desired_color:
                return False
            # Do not detach from an immediately touching upstream same-color segment
            gap_lim = max(self.max_arc_stitch_gap_ms, 75)
            has_upstream = any(
                k != arc_idx
                and solid_arcs[k].color == a0.color
                and -5 <= (a0.start_time - solid_arcs[k].end_time) <= gap_lim
                and math.hypot(a0.x_start - solid_arcs[k].x_end, a0.y_start - solid_arcs[k].y_end) <= 0.14
                for k in range(len(solid_arcs))
            )
            if has_upstream:
                return False
            comp: set[int] = {arc_idx}
            stack = [arc_idx]
            while stack:
                u = stack.pop()
                au = solid_arcs[u]
                for v, av in enumerate(solid_arcs):
                    if v in comp or av.color not in (0, 1):
                        continue
                    if self._arcs_overlap(au, av, margin):
                        comp.add(v)
                        stack.append(v)
                    elif (
                        -5 <= (av.start_time - au.end_time) <= gap_lim
                        and math.hypot(av.x_start - au.x_end, av.y_start - au.y_end) <= 0.14
                    ):
                        comp.add(v)
                        stack.append(v)
            # Refuse if component would bleed backward before a0.start_time - margin
            if any(solid_arcs[idx].start_time < a0.start_time - margin for idx in comp):
                return False
            # Do not flip against a clear solo-arc sightread layout (e.g. left-starting arc with right notes -> keep BLUE)
            comp_arcs = sorted([solid_arcs[idx] for idx in comp], key=lambda a: (a.start_time, a.end_time))
            comp_has_dual = any(
                o.color in (0, 1)
                and o.color != a.color
                and min(a.end_time, o.end_time) - max(a.start_time, o.start_time) > 30
                for a in comp_arcs
                for o in solid_arcs
            )
            if not comp_has_dual:
                pref_col = self._chain_sightread_preferred_color(comp_arcs, taps, holds, arctap_triples, margin)
                if pref_col is not None and pref_col != desired_color:
                    return False
            for idx in comp:
                nc = 1 - solid_arcs[idx].color
                for j, other in enumerate(solid_arcs):
                    if j == idx:
                        continue
                    oc = (1 - other.color) if (j in comp and other.color in (0, 1)) else other.color
                    if oc == nc and self._arcs_overlap(solid_arcs[idx], other, margin):
                        return False
            for idx in comp:
                solid_arcs[idx].color = 1 - solid_arcs[idx].color
            return True

        for stream in streams:
            m = len(stream)
            t_first = stream[0]["t"]
            fdt_entry = _fast_dt_at(t_first)

            # Detect a unique outgoing non-chorded Hold immediately following this stream
            t_last_init = stream[-1]["t"]
            fdt_exit_init = _fast_dt_at(t_last_init)
            out_holds = [
                h for h in holds
                if h.lane in (1, 2, 3, 4) and 15 < (h.start_time - t_last_init) <= fdt_exit_init
            ]
            out_hold: Optional[HoldNote] = None
            if len(out_holds) == 1:
                cand_h = out_holds[0]
                chord_at_h = (
                    any(abs(nd["t"] - cand_h.start_time) <= 25 for nd in inst)
                    or any(abs(sa.start_time - cand_h.start_time) <= 25 for sa in solid_arcs)
                )
                if not chord_at_h:
                    out_hold = cand_h

            # 1. Determine entry hand h0 (0=L, 1=R): anchor to an immediately ending single arc/hold if within fdt_entry,
            #    otherwise pick whichever parity minimizes natural left/right crossings (what players read first).
            anchored_h0: Optional[int] = None
            ending_arcs = [
                a for a in solid_arcs
                if a.color in (0, 1) and 0 <= (t_first - a.end_time) <= fdt_entry
            ]
            if len({a.color for a in ending_arcs}) == 1:
                anchored_h0 = 1 - ending_arcs[-1].color
            else:
                ending_holds = [h for h in holds if 0 <= (t_first - h.end_time) <= fdt_entry]
                if len(ending_holds) == 1:
                    anchored_h0 = 0 if ending_holds[0].lane >= 3 else 1

            if anchored_h0 is not None:
                h0 = anchored_h0
            else:
                def _parity_cost(start_h: int) -> float:
                    cost = 0.0
                    xs = [_get_x(nd) for nd in stream]
                    for k in range(m):
                        hk = (start_h + k) % 2
                        # Prefer natural side (L<=0.5, R>=0.5)
                        if hk == 0 and xs[k] > 0.50:
                            cost += (xs[k] - 0.50)
                        elif hk == 1 and xs[k] < 0.50:
                            cost += (0.50 - xs[k])
                        if k > 0:
                            xl = xs[k - 1] if (start_h + k - 1) % 2 == 0 else xs[k]
                            xr = xs[k] if hk == 1 else xs[k - 1]
                            if xl > xr + 0.04:
                                cost += 2.0 * (xl - xr)
                    return cost

                h0_nat = 0 if _parity_cost(0) <= _parity_cost(1) else 1
                h0 = h0_nat
                if out_hold is not None and m <= 4 and all(nd["movable"] for nd in stream):
                    h_last_nat = (h0_nat + m - 1) % 2
                    xp_nat = _get_x(stream[-1])
                    xh = _lane_to_x(out_hold.lane)
                    xl_h, xr_h = (xp_nat, xh) if h_last_nat == 0 else (xh, xp_nat)
                    crosses_h = xl_h > xr_h + 0.04
                    jacks_h = stream[-1]["kind"] == "tap" and stream[-1]["obj"].lane == out_hold.lane
                    if crosses_h or jacks_h:
                        h_hold = 0 if out_hold.lane <= 2 else 1
                        h0 = (h_hold - m) % 2

            hands = [(h0 + k) % 2 for k in range(m)]

            # 2. Swap inverted adjacent same-dimension pairs cleanly before individual remapping:
            #    e.g. L=AT(1.00) -> R=AT(0.00) becomes L=AT(0.00) -> R=AT(1.00);
            #    e.g. L=TAP(4) -> R=TAP(3) (when isolated 2-tap group) becomes L=TAP(3) -> R=TAP(4).
            k = 0
            while k + 1 < m:
                n1, n2 = stream[k], stream[k + 1]
                h1, h2 = hands[k], hands[k + 1]
                if n1["kind"] == "at" and n2["kind"] == "at" and n1["movable"] and n2["movable"]:
                    x1, x2 = _get_x(n1), _get_x(n2)
                    crossed = (h1 == 0 and x1 > x2 + 0.05) or (h1 == 1 and x1 < x2 - 0.05)
                    if crossed:
                        _set_at_x(n1, x2)
                        _set_at_x(n2, x1)
                        k += 2
                        continue
                elif (
                    n1["kind"] == "tap"
                    and n2["kind"] == "tap"
                    and n1["movable"]
                    and n2["movable"]
                    and (k == 0 or stream[k - 1]["kind"] == "at")
                    and (k + 2 == m or stream[k + 2]["kind"] == "at")
                ):
                    l1, l2 = n1["obj"].lane, n2["obj"].lane
                    crossed = (h1 == 0 and l1 > l2) or (h1 == 1 and l1 < l2)
                    if crossed:
                        n1["obj"].lane, n2["obj"].lane = l2, l1
                        k += 2
                        continue
                k += 1

            # 3. Eliminate fast 3-lane monotone keyboard rolls (1-2-3, 2-3-4, 3-2-1, 4-3-2) while keeping L < R uncrossed
            for k in range(m - 2):
                a, b, c = stream[k], stream[k + 1], stream[k + 2]
                if not (a["kind"] == b["kind"] == c["kind"] == "tap" and a["movable"] and b["movable"] and c["movable"]):
                    continue
                ls = [a["obj"].lane, b["obj"].lane, c["obj"].lane]
                if ls in ([1, 2, 3], [2, 3, 4], [3, 2, 1], [4, 3, 2]):
                    # Map each note in the 3-tap roll to its natural uncrossed hand half, preserving outer/inner feel
                    for nd, hk in ((a, hands[k]), (b, hands[k + 1]), (c, hands[k + 2])):
                        ln = nd["obj"].lane
                        if hk == 0 and ln >= 3:
                            nd["obj"].lane = 2 if ln == 3 else 1
                        elif hk == 1 and ln <= 2:
                            nd["obj"].lane = 3 if ln == 2 else 4
                    # If first & third collapsed to identical lane inside a monotone roll, keep clean trill (L-R-L / R-L-R)
                    if a["obj"].lane == b["obj"].lane:
                        b["obj"].lane = 3 if hands[k + 1] == 1 else 2
                    if b["obj"].lane == c["obj"].lane:
                        c["obj"].lane = 2 if hands[k + 2] == 0 else 3

            # 4. Resolve any remaining fast hand crossings (x_L > x_R + 0.04) or same-lane fast jacks,
            #    preserving already-uncrossed tight trills like 1-2-1-2 (L=1,R=2) and 3-4-3-4 (L=3,R=4).
            for k in range(1, m):
                prev_nd, cur_nd = stream[k - 1], stream[k]
                hp, hc = hands[k - 1], hands[k]
                xp, xc = _get_x(prev_nd), _get_x(cur_nd)
                xl, xr = (xp, xc) if hp == 0 else (xc, xp)
                same_lane_tap = (
                    (not self._allow_fast_jacks_at(cur_nd["t"]))
                    and prev_nd["kind"] == "tap"
                    and cur_nd["kind"] == "tap"
                    and prev_nd["obj"].lane == cur_nd["obj"].lane
                )
                if xl <= xr + 0.04 and not same_lane_tap:
                    continue

                # First fix prev_nd only if prev_nd is on the WRONG half relative to center while cur_nd is fine
                if (
                    prev_nd["kind"] == "tap"
                    and prev_nd["movable"]
                    and ((hp == 0 and prev_nd["obj"].lane >= 3 and xc >= 0.35) or (hp == 1 and prev_nd["obj"].lane <= 2 and xc <= 0.65))
                ):
                    new_pl = (2 if prev_nd["obj"].lane == 3 else 1) if hp == 0 else (3 if prev_nd["obj"].lane == 2 else 4)
                    # Only apply if it doesn't cross with k-2
                    ok_prev = True
                    if k >= 2:
                        xpp = _get_x(stream[k - 2])
                        npx = _lane_to_x(new_pl)
                        ok_prev = (npx <= xpp + 0.04) if hp == 0 else (xpp <= npx + 0.04)
                    if ok_prev:
                        prev_nd["obj"].lane = new_pl
                        xp = _get_x(prev_nd)
                        xl, xr = (xp, xc) if hp == 0 else (xc, xp)
                        if xl <= xr + 0.04 and not (cur_nd["kind"] == "tap" and cur_nd["obj"].lane == new_pl):
                            continue

                # Otherwise remap cur_nd cleanly to satisfy x_L <= x_R (outer/inner mirror preserves contour!)
                if cur_nd["kind"] == "tap" and cur_nd["movable"]:
                    ln = cur_nd["obj"].lane
                    if hc == 0:
                        cand_order = [1, 2] if ln in (1, 4) else [2, 1]
                        valid = [c for c in cand_order if _lane_to_x(c) <= xp + 0.04 and not (prev_nd["kind"] == "tap" and prev_nd["obj"].lane == c)]
                        if out_hold is not None and k == m - 2 and (out_hold.start_time - cur_nd["t"]) <= 125 and len(valid) >= 2:
                            non_h = [c for c in valid if c != out_hold.lane]
                            if non_h:
                                valid = non_h
                        cur_nd["obj"].lane = valid[0] if valid else 1
                    else:
                        cand_order = [4, 3] if ln in (1, 4) else [3, 4]
                        valid = [c for c in cand_order if xp <= _lane_to_x(c) + 0.04 and not (prev_nd["kind"] == "tap" and prev_nd["obj"].lane == c)]
                        if out_hold is not None and k == m - 2 and (out_hold.start_time - cur_nd["t"]) <= 125 and len(valid) >= 2:
                            non_h = [c for c in valid if c != out_hold.lane]
                            if non_h:
                                valid = non_h
                        cur_nd["obj"].lane = valid[0] if valid else 4
                elif cur_nd["kind"] == "at" and cur_nd["movable"]:
                    mirrored = round(1.0 - xc, 2)
                    if hc == 0:
                        if mirrored <= xp + 0.04:
                            _set_at_x(cur_nd, mirrored)
                        else:
                            _set_at_x(cur_nd, max(0.0, min(0.25, xp - 0.15)))
                    else:
                        if xp <= mirrored + 0.04:
                            _set_at_x(cur_nd, mirrored)
                        else:
                            _set_at_x(cur_nd, min(1.0, max(0.75, xp + 0.15)))

            # Re-verify no 3-lane monotone keyboard roll remained after step 4
            for k in range(m - 2):
                a, b, c = stream[k], stream[k + 1], stream[k + 2]
                if a["kind"] == b["kind"] == c["kind"] == "tap" and a["movable"] and b["movable"] and c["movable"]:
                    ls = [a["obj"].lane, b["obj"].lane, c["obj"].lane]
                    if ls in ([1, 2, 3], [2, 3, 4], [3, 2, 1], [4, 3, 2]):
                        hc = hands[k + 2]
                        c["obj"].lane = (1 if a["obj"].lane == 2 else 2) if hc == 0 else (4 if a["obj"].lane == 3 else 3)

            # 4b. Avoid introducing a fast same-lane jack (<= 105ms) against an immediately adjacent chord/sustained tap at stream boundaries
            def _fix_boundary_jack(pos: int, neighbor_pos: int, direction: int) -> None:
                nd = stream[pos]
                if not (nd["kind"] == "tap" and nd["movable"]):
                    return
                t_nd = nd["t"]
                ln = nd["obj"].lane
                has_ext_jack = any(
                    tp is not nd["obj"]
                    and tp.lane == ln
                    and (15 < ((tp.time - t_nd) if direction > 0 else (t_nd - tp.time)) <= 105)
                    for tp in taps
                )
                if not has_ext_jack:
                    return
                hk = hands[pos]
                alt = (2 if ln == 1 else 1) if hk == 0 else (4 if ln == 3 else 3)
                nb = stream[neighbor_pos]
                if nb["kind"] == "tap" and nb["obj"].lane == alt:
                    return
                x_alt = _lane_to_x(alt)
                x_nb = _get_x(nb)
                xl, xr = (x_alt, x_nb) if hk == 0 else (x_nb, x_alt)
                if xl > xr + 0.04:
                    return
                if any(
                    tp is not nd["obj"]
                    and tp.lane == alt
                    and (15 < ((tp.time - t_nd) if direction > 0 else (t_nd - tp.time)) <= 105)
                    for tp in taps
                ):
                    return
                # Don't introduce a 3-lane monotone roll with stream neighbors
                if m >= 3:
                    if direction > 0 and stream[-3]["kind"] == stream[-2]["kind"] == "tap":
                        if [stream[-3]["obj"].lane, stream[-2]["obj"].lane, alt] in ([1, 2, 3], [2, 3, 4], [3, 2, 1], [4, 3, 2]):
                            return
                    elif direction < 0 and stream[1]["kind"] == stream[2]["kind"] == "tap":
                        if [alt, stream[1]["obj"].lane, stream[2]["obj"].lane] in ([1, 2, 3], [2, 3, 4], [3, 2, 1], [4, 3, 2]):
                            return
                nd["obj"].lane = alt

            if not self._allow_fast_jacks_at(stream[0]["t"]):
                _fix_boundary_jack(0, 1, -1)
            if not self._allow_fast_jacks_at(stream[m - 1]["t"]):
                _fix_boundary_jack(m - 1, m - 2, +1)

            # 5. Match outgoing single solid arc color to the FREE alternating hand (fixes ~737 combo R-L-R -> RED arc!)
            t_last = stream[-1]["t"]
            h_last = hands[-1]
            fdt_exit = _fast_dt_at(t_last)
            outgoing_idxs = [
                ai for ai, sa in enumerate(solid_arcs)
                if sa.color in (0, 1) and 15 < (sa.start_time - t_last) <= fdt_exit
            ]
            if outgoing_idxs:
                min_st = min(solid_arcs[ai].start_time for ai in outgoing_idxs)
                head_idxs = [ai for ai in outgoing_idxs if (solid_arcs[ai].start_time - min_st) <= 25]
                if len(head_idxs) == 1:
                    h_arc = solid_arcs[head_idxs[0]]
                    has_chord_at_head = (
                        any(abs(nd["t"] - h_arc.start_time) <= 25 for nd in inst)
                        or any(abs(h.start_time - h_arc.start_time) <= 25 for h in holds)
                    )
                    if not has_chord_at_head:
                        expected_color = 1 - h_last  # 0=BLUE(L), 1=RED(R)
                        _try_flip_outgoing_arc(head_idxs[0], expected_color)

            # 5b. Match outgoing single Hold lane to the FREE alternating hand (avoids e.g. R-L-R -> L1 Hold jump)
            if out_hold is not None:
                h_next = 1 - h_last
                xp_end = _get_x(stream[-1])
                xh_cur = _lane_to_x(out_hold.lane)
                xl_h, xr_h = (xp_end, xh_cur) if h_last == 0 else (xh_cur, xp_end)
                jacks_out_h = stream[-1]["kind"] == "tap" and stream[-1]["obj"].lane == out_hold.lane
                if xl_h > xr_h + 0.04 or jacks_out_h:
                    base_cands = [1, 2] if h_next == 0 else [4, 3]
                    mirror_ln = 5 - out_hold.lane
                    if mirror_ln in base_cands:
                        cands = [mirror_ln] + [c for c in base_cands if c != mirror_ln]
                    else:
                        cands = base_cands
                    t_mid_h = 0.5 * (out_hold.start_time + out_hold.end_time)
                    for cand_ln in cands:
                        xc = _lane_to_x(cand_ln)
                        xl_c, xr_c = (xp_end, xc) if h_last == 0 else (xc, xp_end)
                        if xl_c > xr_c + 0.04:
                            continue
                        if stream[-1]["kind"] == "tap" and stream[-1]["obj"].lane == cand_ln:
                            continue
                        if any(
                            oh is not out_hold
                            and oh.lane == cand_ln
                            and oh.start_time <= (out_hold.end_time + 15)
                            and oh.end_time >= (out_hold.start_time - 105)
                            for oh in holds
                        ):
                            continue
                        if any(
                            tp.lane == cand_ln and (out_hold.start_time - 105) <= tp.time <= (out_hold.end_time + 15)
                            for tp in taps
                        ):
                            continue
                        wx_c = _lane_world_x(cand_ln)
                        arc_collides = False
                        for sa in solid_arcs:
                            for t_chk in (out_hold.start_time, t_mid_h):
                                if (sa.start_time - chord_win) <= t_chk <= (sa.end_time + margin):
                                    t_ev_sa = float(min(sa.end_time, max(sa.start_time, t_chk)))
                                    sax, say = evaluate_arc_position(sa, t_ev_sa)
                                    if say <= 0.45 and abs(sax - wx_c) <= 0.26:
                                        arc_collides = True
                                        break
                            if arc_collides:
                                break
                        if not arc_collides:
                            out_hold.lane = cand_ln
                            break

        # 6. Final sweep: widen any remaining chord-boundary fast 3-lane monotone rolls (e.g. [1+AT] -> 2 -> 3 => 1 -> 2 -> 4)
        #    while preserving L < R ordering and avoiding same-lane jacks/overlaps.
        taps_ord = sorted(taps, key=lambda tp: (tp.time, tp.lane))
        roll_widens = {
            (1, 2, 3): (2, 4),  # change index+2 lane 3 -> 4
            (4, 3, 2): (2, 1),  # change index+2 lane 2 -> 1
            (2, 3, 4): (0, 1),  # change index+0 lane 2 -> 1
            (3, 2, 1): (0, 4),  # change index+0 lane 3 -> 4
        }
        inst_times_x = [(nd["t"], nd) for nd in inst]
        for k in range(len(taps_ord) - 2):
            t0, t1, t2 = taps_ord[k], taps_ord[k + 1], taps_ord[k + 2]
            key3 = (t0.lane, t1.lane, t2.lane)
            if key3 not in roll_widens:
                continue
            d1 = t1.time - t0.time
            d2 = t2.time - t1.time
            if not (15 < d1 <= 115 and 15 < d2 <= 115):
                continue
            off, new_ln = roll_widens[key3]
            tgt = taps_ord[k + off]
            if tgt.lane not in (1, 2, 3, 4):
                continue
            # Ensure target lane is free from active holds, simultaneous taps, and fast adjacent jacks
            busy_hold = any(
                h.lane == new_ln and (h.start_time - chord_win) <= tgt.time < _effective_end(h.start_time, h.end_time, margin)
                for h in holds
            )
            if busy_hold:
                continue
            busy_tap = any(
                tp is not tgt and tp.lane == new_ln and abs(tp.time - tgt.time) <= 105
                for tp in taps_ord
            )
            if busy_tap:
                continue
            # Ensure target lane does not collide with an active low solid arc or sweep corner trap
            hits_low_arc = False
            nx_world = _lane_world_x(new_ln)
            for sa in solid_arcs:
                if (sa.start_time - chord_win) <= tgt.time <= (sa.end_time + margin):
                    t_ev_sa = float(min(sa.end_time, max(sa.start_time, tgt.time)))
                    sax, say = evaluate_arc_position(sa, t_ev_sa)
                    blue_trap = sa.color == 0 and sa.x_start >= 0.70 and sa.x_end <= 0.30 and min(sa.y_start, sa.y_end, say) <= 0.40 and new_ln == 1
                    red_trap = sa.color == 1 and sa.x_start <= 0.30 and sa.x_end >= 0.70 and min(sa.y_start, sa.y_end, say) <= 0.40 and new_ln == 4
                    if blue_trap or red_trap or (say <= 0.45 and abs(sax - nx_world) <= 0.26):
                        hits_low_arc = True
                        break
            if hits_low_arc:
                continue
            # Ensure widening doesn't cross an adjacent fast ArcTap on the outside edge
            nx = _lane_to_x(new_ln)
            crosses_sky = False
            for t_ev, nd in inst_times_x:
                if nd["kind"] != "at":
                    continue
                if 15 < abs(t_ev - tgt.time) <= _fast_dt_at(tgt.time):
                    ax = _get_x(nd)
                    # Moving outer right (3->4) could cross if AT is held on right? Only if AT is strictly to left of 4 when AT is R.
                    if new_ln == 4 and 0.625 <= ax < nx - 0.04:
                        crosses_sky = True
                        break
                    if new_ln == 1 and nx + 0.04 < ax <= 0.375:
                        crosses_sky = True
                        break
            if crosses_sky:
                continue
            old_ln = tgt.lane
            tgt.lane = new_ln
            # Revert if widening introduced a new adjacent 3-lane roll
            new_roll = False
            for ck in range(max(0, k + off - 2), min(len(taps_ord) - 2, k + off + 1)):
                c3 = (taps_ord[ck].lane, taps_ord[ck + 1].lane, taps_ord[ck + 2].lane)
                if c3 in roll_widens and 15 < (taps_ord[ck + 1].time - taps_ord[ck].time) <= 115 and 15 < (taps_ord[ck + 2].time - taps_ord[ck + 1].time) <= 115:
                    new_roll = True
                    break
            if new_roll:
                tgt.lane = old_ln

        return items

    def _clean_container_sub_playable_glitches(self, items: list, root_timings: list[TimingEvent]) -> list:
        """Drop unplayable non-chord quantization double-hit glitches faster than 24th notes (e.g. 17..42ms at 222 BPM)."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        local_timings = sorted([ev for ev in items if isinstance(ev, TimingEvent)], key=lambda x: x.time)
        timings = local_timings if local_timings else root_timings
        for ev in items:
            if isinstance(ev, TimingGroup) and not ev.is_noinput:
                ev.events = self._clean_container_sub_playable_glitches(ev.events, timings)

        # Collect instant events: (time, is_standalone_drop_ok, obj_id)
        inst_rows: list[tuple[int, bool, int]] = []
        for ev in items:
            if isinstance(ev, TapNote):
                inst_rows.append((ev.time, True, id(ev)))
            elif isinstance(ev, ArcNote) and not ev.is_solid and ev.arctaps:
                is_sa = len(ev.arctaps) == 1 and (ev.end_time - ev.start_time) <= 2
                for at in ev.arctaps:
                    inst_rows.append((at.time, is_sa, id(ev) if is_sa else id(at)))
        if len(inst_rows) < 2:
            return items

        inst_rows.sort(key=lambda r: r[0])
        drop_ids: set[int] = set()
        last_kept_t = inst_rows[0][0]
        for k in range(1, len(inst_rows)):
            t_cur, can_drop, oid = inst_rows[k]
            dt = t_cur - last_kept_t
            if dt <= 15:
                continue  # simultaneous chord
            bpm = abs(compute_bpm_at(timings, t_cur))
            if bpm < 30.0:
                bpm = 150.0
            min_dt = min(44, max(28, int(round((60000.0 / bpm) * 0.16))))
            if can_drop and 15 < dt < min_dt:
                drop_ids.add(oid)
            else:
                last_kept_t = t_cur

        if not drop_ids:
            return items
        return [ev for ev in items if id(ev) not in drop_ids]

    def _fix_container_one_hand_bursts(self, items: list) -> list:
        """Prevent impossible single-hand rapid jacks (<=95ms) and full-width sky ArcTap teleports while the other hand holds a Hold/Arc."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        for ev in items:
            if isinstance(ev, TimingGroup) and not ev.is_noinput:
                ev.events = self._fix_container_one_hand_bursts(ev.events)

        holds = [ev for ev in items if isinstance(ev, HoldNote) and (ev.end_time - ev.start_time) >= 120 and ev.lane in (1, 2, 3, 4)]
        arcs = [ev for ev in items if isinstance(ev, ArcNote) and ev.is_solid and (ev.end_time - ev.start_time) >= 120 and ev.color in (0, 1)]
        if not holds and not arcs:
            return items

        locked_spans: list[tuple[int, int, int]] = []
        for h in holds:
            locked_spans.append((h.start_time, h.end_time, 0 if h.lane <= 2 else 1))
        for a in arcs:
            locked_spans.append((a.start_time, a.end_time, a.color))

        # Gather all instant items: {"t", "kind", "obj", "movable", "x"}
        inst: list[dict] = []
        for ev in items:
            if isinstance(ev, TapNote):
                inst.append({"t": ev.time, "kind": "tap", "obj": ev, "movable": False, "x": _lane_to_x(ev.lane)})
            elif isinstance(ev, ArcNote) and not ev.is_solid and ev.arctaps:
                is_sa = len(ev.arctaps) == 1 and (ev.end_time - ev.start_time) <= 2
                for at in ev.arctaps:
                    ax, _ = evaluate_arc_position(ev, float(at.time))
                    inst.append({"t": at.time, "kind": "at", "obj": ev, "movable": is_sa, "x": float(ax)})
        if len(inst) < 2:
            return items
        inst.sort(key=lambda d: (d["t"], 0 if d["kind"] == "tap" else 1))

        drop_obj_ids: set[int] = set()
        for s_t, e_t, locked_side in locked_spans:
            inside = [nd for nd in inst if (s_t + 15) < nd["t"] < (e_t - 15) and id(nd["obj"]) not in drop_obj_ids]
            if not inside:
                continue
            # Also include a note right at e_t if it continues a 1-hand chain
            tail_nds = [
                nd for nd in inst
                if (e_t - 15) <= nd["t"] <= (e_t + 5)
                and id(nd["obj"]) not in drop_obj_ids
                and (nd["t"] - inside[-1]["t"]) <= 185
            ]
            span_nds = inside + tail_nds

            # 1. Drop impossible single-hand rapid hits (15 < dt <= 95ms)
            kept_span: list[dict] = [span_nds[0]]
            for nd in span_nds[1:]:
                dt = nd["t"] - kept_span[-1]["t"]
                if 15 < dt <= 95 and (nd["kind"] == "tap" or nd["movable"]):
                    drop_obj_ids.add(id(nd["obj"]))
                else:
                    kept_span.append(nd)

            # 2. Smooth bouncing/teleporting standalone sky ArcTaps played by the single free hand
            at_runs: list[list[dict]] = []
            cur_run: list[dict] = []
            for nd in kept_span:
                if nd["kind"] == "at" and nd["movable"]:
                    if cur_run and 15 < (nd["t"] - cur_run[-1]["t"]) <= 185:
                        cur_run.append(nd)
                    else:
                        if len(cur_run) >= 2:
                            at_runs.append(cur_run)
                        cur_run = [nd]
                else:
                    if len(cur_run) >= 2:
                        at_runs.append(cur_run)
                    cur_run = []
            if len(cur_run) >= 2:
                at_runs.append(cur_run)

            for run in at_runs:
                has_big_jump = any(
                    ((run[k]["t"] - run[k - 1]["t"]) <= 115 and abs(run[k]["x"] - run[k - 1]["x"]) > 0.40)
                    or ((run[k]["t"] - run[k - 1]["t"]) <= 185 and abs(run[k]["x"] - run[k - 1]["x"]) > 0.55)
                    for k in range(1, len(run))
                )
                if not has_big_jump:
                    continue
                # Anchor start gently toward the free hand's natural half if starting on locked edge
                x0 = run[0]["x"]
                if locked_side == 1 and x0 >= 0.75:
                    x0 = 0.50
                elif locked_side == 0 and x0 <= 0.25:
                    x0 = 0.50
                x0 = round(x0 * 20.0) / 20.0
                run[0]["obj"].x_start = x0
                run[0]["obj"].x_end = x0
                run[0]["x"] = x0
                for k in range(1, len(run)):
                    dt = run[k]["t"] - run[k - 1]["t"]
                    prev_x = run[k - 1]["x"]
                    orig_x = run[k]["x"]
                    # Compress contour cleanly into free hand's side while limiting per-step horizontal travel
                    tgt_x = (0.50 * orig_x) if locked_side == 1 else (0.50 + 0.50 * orig_x)
                    step_lim = 0.25 if dt <= 115 else 0.40
                    nx = max(prev_x - step_lim, min(prev_x + step_lim, tgt_x))
                    nx = round(max(0.0, min(1.0, nx)) * 20.0) / 20.0
                    run[k]["obj"].x_start = nx
                    run[k]["obj"].x_end = nx
                    run[k]["x"] = nx

        if not drop_obj_ids:
            return items
        return [ev for ev in items if id(ev) not in drop_obj_ids]

    def _moderate_container_overcharted_streams(
        self,
        items: list,
        root_timings: list[TimingEvent],
        target_rating: float,
    ) -> list:
        """Safety-net stream moderator: only activates when <=80ms fast-attack share far exceeds target_rating tier."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        local_timings = sorted([ev for ev in items if isinstance(ev, TimingEvent)], key=lambda x: x.time)
        timings = local_timings if local_timings else root_timings
        for ev in items:
            if isinstance(ev, TimingGroup) and not ev.is_noinput:
                ev.events = self._moderate_container_overcharted_streams(ev.events, timings, target_rating)

        max_fast_r = expected_fast_ratio_for_rating(target_rating)
        bpm_m = abs(timings[0].bpm) if timings else 180.0
        fast_dt = fast_16th_threshold_ms(bpm_m)
        taps = [ev for ev in items if isinstance(ev, TapNote)]
        holds = [ev for ev in items if isinstance(ev, HoldNote) and ev.end_time > ev.start_time]
        arcs = [ev for ev in items if isinstance(ev, ArcNote) and ev.is_solid and ev.end_time > ev.start_time]
        sa_ats = [
            (ev.arctaps[0].time, ev)
            for ev in items
            if isinstance(ev, ArcNote) and not ev.is_solid and len(ev.arctaps) == 1 and (ev.end_time - ev.start_time) <= 2
        ]
        all_at_times = [
            at.time
            for ev in items
            if isinstance(ev, ArcNote) and not ev.is_solid and ev.arctaps
            for at in ev.arctaps
        ]
        all_inst_t = sorted([tp.time for tp in taps] + all_at_times)
        distinct_t: list[int] = []
        for t in all_inst_t:
            if not distinct_t or (t - distinct_t[-1]) > 15:
                distinct_t.append(t)
        if len(distinct_t) < 30:
            return items

        n_iv = len(distinct_t) - 1
        n_fast = sum(1 for k in range(1, len(distinct_t)) if (distinct_t[k] - distinct_t[k - 1]) <= fast_dt)
        fast_ratio = n_fast / float(n_iv)
        headroom = 0.10 if target_rating >= 11.0 else 0.06
        if fast_ratio <= (max_fast_r + headroom):
            return items

        # Thin long uninterrupted 16th single-note streams into crisp bursts + 8th-note breathers
        burst_keep = 3 if target_rating < 10.9 else (8 if target_rating < 11.4 else 12)
        chord_win = self.chord_window_ms

        nodes = sorted(
            [(tp.time, tp) for tp in taps] + [(t_at, ev) for t_at, ev in sa_ats],
            key=lambda x: x[0],
        )

        def _is_protected(idx: int) -> bool:
            t = nodes[idx][0]
            if self._preserve_fast_stream_at(t):
                return True
            if idx > 0 and (t - nodes[idx - 1][0]) <= chord_win:
                return True
            if idx + 1 < len(nodes) and (nodes[idx + 1][0] - t) <= chord_win:
                return True
            if any((a.start_time - chord_win) <= t <= (a.end_time + chord_win) for a in arcs):
                return True
            if any((h.start_time - chord_win) <= t <= (h.end_time + chord_win) for h in holds):
                return True
            return False

        fast_runs: list[list[tuple[int, object]]] = []
        cur_r: list[tuple[int, object]] = []
        for idx, nd in enumerate(nodes):
            if _is_protected(idx):
                if len(cur_r) >= 3:
                    fast_runs.append(cur_r)
                cur_r = []
                continue
            if cur_r and 15 < (nd[0] - cur_r[-1][0]) <= (fast_dt + 2):
                cur_r.append(nd)
            else:
                if len(cur_r) >= 3:
                    fast_runs.append(cur_r)
                cur_r = [nd]
        if len(cur_r) >= 3:
            fast_runs.append(cur_r)

        # Pass A: Sort longest runs first so the heaviest deathstreams are eased first
        fast_runs.sort(key=len, reverse=True)
        drop_ids: set[int] = set()
        target_ratio = max_fast_r + 0.02

        def _current_fast_ratio() -> float:
            rem_t = sorted(
                [tp.time for tp in taps if id(tp) not in drop_ids]
                + [
                    at.time
                    for ev in items
                    if isinstance(ev, ArcNote) and not ev.is_solid and ev.arctaps and id(ev) not in drop_ids
                    for at in ev.arctaps
                ]
            )
            dt_list: list[int] = []
            for t in rem_t:
                if not dt_list or (t - dt_list[-1]) > 15:
                    dt_list.append(t)
            if len(dt_list) < 2:
                return 0.0
            nf = sum(1 for k in range(1, len(dt_list)) if (dt_list[k] - dt_list[k - 1]) <= fast_dt)
            return nf / float(len(dt_list) - 1)

        for run in fast_runs:
            if len(run) < burst_keep + 2:
                continue
            if _current_fast_ratio() <= target_ratio:
                break
            kept_streak = 1
            k = 1
            while k < len(run):
                if kept_streak >= burst_keep and (k + 1) < len(run):
                    # Drop offbeat 16th note at index k -> merges (k-1)->(k+1) into a clean 8th note
                    drop_ids.add(id(run[k][1]))
                    kept_streak = 1
                    k += 2
                else:
                    kept_streak += 1
                    k += 1

        # Pass B: Re-scan surviving contiguous 16th bursts after Pass A (including newly split 3-note bursts)
        # and convert alternating bursts into crisp 8th-note phrasing until exact fast_ratio <= target_ratio.
        if _current_fast_ratio() > target_ratio:
            surv_runs: list[list[tuple[int, object]]] = []
            cur_s: list[tuple[int, object]] = []
            for idx, nd in enumerate(nodes):
                if id(nd[1]) in drop_ids:
                    if len(cur_s) >= 3:
                        surv_runs.append(cur_s)
                    cur_s = []
                    continue
                if _is_protected(idx):
                    if len(cur_s) >= 3:
                        surv_runs.append(cur_s)
                    cur_s = []
                    continue
                if cur_s and 15 < (nd[0] - cur_s[-1][0]) <= (fast_dt + 2):
                    cur_s.append(nd)
                else:
                    if len(cur_s) >= 3:
                        surv_runs.append(cur_s)
                    cur_s = [nd]
            if len(cur_s) >= 3:
                surv_runs.append(cur_s)

            # Even bursts first (keeps alternating burst + 8th breather musicality), then odd bursts if still over target
            for parity in (0, 1):
                if _current_fast_ratio() <= target_ratio:
                    break
                for r_idx, run in enumerate(surv_runs):
                    if r_idx % 2 != parity:
                        continue
                    if _current_fast_ratio() <= target_ratio:
                        break
                    # Drop offbeat index 1 so beat head (0) -> (2) becomes a clean 8th note
                    drop_ids.add(id(run[1][1]))

        if not drop_ids:
            return items
        return [ev for ev in items if id(ev) not in drop_ids]

    def _fix_container_single_arc_sightread_colors(
        self,
        items: list,
        root_timings: Optional[list[TimingEvent]] = None,
    ) -> list:
        """Optimize connected arc-component colors (solo & dual) for natural Arcaea sightreading without breaking fast-stream exits or cross-hand head chords."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        local_timings = sorted([ev for ev in items if isinstance(ev, TimingEvent)], key=lambda x: x.time)
        timings = local_timings if local_timings else (root_timings or [TimingEvent(0, 150.0, 4.0)])

        for ev in items:
            if isinstance(ev, TimingGroup) and not ev.is_noinput:
                ev.events = self._fix_container_single_arc_sightread_colors(ev.events, timings)

        taps = [ev for ev in items if isinstance(ev, TapNote)]
        holds = [ev for ev in items if isinstance(ev, HoldNote) and ev.end_time > ev.start_time]
        slams = [ev for ev in items if isinstance(ev, ArcNote) and ev.is_solid and ev.end_time <= ev.start_time]
        solid_arcs = sorted(
            [ev for ev in items if isinstance(ev, ArcNote) and ev.is_solid and ev.end_time > ev.start_time],
            key=lambda a: (a.start_time, a.end_time, a.color),
        )
        if not solid_arcs:
            return items

        arctap_triples: list[tuple[int, float, float]] = []
        for ev in items:
            if isinstance(ev, ArcNote) and not ev.is_solid and ev.arctaps:
                for at in ev.arctaps:
                    ax, ay = evaluate_arc_position(ev, float(at.time))
                    arctap_triples.append((at.time, float(ax), float(ay)))

        inst_times = sorted([tp.time for tp in taps] + [t_at for t_at, _, _ in arctap_triples])

        # Build solo (non-chorded) instant list for detecting consecutive same-side taps before an arc head
        all_inst_xy = sorted(
            [(tp.time, _lane_to_x(tp.lane)) for tp in taps] + [(t_at, ax) for t_at, ax, _ in arctap_triples],
            key=lambda z: z[0],
        )
        solo_inst_xy: list[tuple[int, float]] = []
        for idx_i, (ti, xi) in enumerate(all_inst_xy):
            is_ch = (idx_i > 0 and (ti - all_inst_xy[idx_i - 1][0]) <= 15) or (
                idx_i + 1 < len(all_inst_xy) and (all_inst_xy[idx_i + 1][0] - ti) <= 15
            )
            has_h = any((h.start_time - 15) <= ti <= (h.end_time + 15) for h in holds)
            if not is_ch and not has_h:
                solo_inst_xy.append((ti, xi))

        def _fast_dt_at(t_ms: int) -> int:
            bpm = abs(compute_bpm_at(timings, t_ms))
            if bpm < 30.0:
                bpm = 150.0
            return int(max(80, min(118, round((60000.0 / bpm) * 0.38))))

        margin = self.release_margin_ms
        gap_lim = max(self.max_arc_stitch_gap_ms, 75)
        n = len(solid_arcs)

        def _same_col_chain(a: ArcNote, b: ArcNote) -> bool:
            if a.color != b.color:
                return False
            dt = b.start_time - a.end_time
            if -5 <= dt <= gap_lim and math.hypot(b.x_start - a.x_end, b.y_start - a.y_end) <= 0.14:
                return True
            if -5 <= dt <= 25:
                return any(
                    s.color == a.color
                    and abs(s.start_time - a.end_time) <= 25
                    and math.hypot(s.x_start - a.x_end, s.y_start - a.y_end) <= 0.15
                    and math.hypot(s.x_end - b.x_start, s.y_end - b.y_start) <= 0.15
                    for s in slams
                )
            return False

        def _opp_touch_handoff(a: ArcNote, b: ArcNote) -> bool:
            return (
                a.color != b.color
                and -5 <= (b.start_time - a.end_time) <= 25
                and math.hypot(b.x_start - a.x_end, b.y_start - a.y_end) > 0.15
            )

        visited = [False] * n
        for i in range(n):
            if visited[i] or solid_arcs[i].color not in (0, 1):
                continue
            comp: list[int] = [i]
            visited[i] = True
            stack = [i]
            while stack:
                u = stack.pop()
                au = solid_arcs[u]
                for v in range(n):
                    if visited[v] or solid_arcs[v].color not in (0, 1):
                        continue
                    av = solid_arcs[v]
                    if (
                        self._arcs_overlap(au, av, margin)
                        or _same_col_chain(au, av)
                        or _same_col_chain(av, au)
                        or _opp_touch_handoff(au, av)
                        or _opp_touch_handoff(av, au)
                    ):
                        visited[v] = True
                        comp.append(v)
                        stack.append(v)

            comp_arcs = sorted([solid_arcs[idx] for idx in comp], key=lambda a: (a.start_time, a.end_time))
            comp_set = set(comp)
            is_single_color = len({a.color for a in comp_arcs}) == 1
            a0 = comp_arcs[0]
            fdt0 = _fast_dt_at(a0.start_time)
            prev_inst = [t for t in inst_times if t < a0.start_time - 15]
            from_fast_stream = (
                len(prev_inst) >= 2
                and (a0.start_time - prev_inst[-1]) <= fdt0
                and (prev_inst[-1] - prev_inst[-2]) <= fdt0
            )

            # Fast path 1: Preserve existing strict solo-arc sightread checks (e.g. 751-combo & 699-combo)
            should_flip = False
            if is_single_color:
                cur_col = a0.color
                pref_col = self._chain_sightread_preferred_color(comp_arcs, taps, holds, arctap_triples, margin)
                preserve_ch_here = self._preserve_cross_hand_at(a0.start_time)
                if pref_col is not None and pref_col != cur_col and not preserve_ch_here:
                    should_flip = True
                elif pref_col is None and not from_fast_stream and not preserve_ch_here:
                    has_accompanying = any(
                        any((a.start_time - 10) <= tp.time < _effective_end(a.start_time, a.end_time, margin) for tp in taps)
                        or any(min(a.end_time, h.end_time) - max(a.start_time, h.start_time) > 30 for h in holds)
                        or any((a.start_time - 10) <= t_at < _effective_end(a.start_time, a.end_time, margin) for t_at, _, _ in arctap_triples)
                        for a in comp_arcs
                    )
                    after_same_side_arc = any(
                        j not in comp_set
                        and 0 <= (a0.start_time - solid_arcs[j].end_time) <= fdt0
                        and (
                            (a0.x_start >= 0.75 and solid_arcs[j].x_end >= 0.50)
                            or (a0.x_start <= 0.25 and solid_arcs[j].x_end <= 0.50)
                        )
                        for j in range(n)
                    )
                    if not has_accompanying and not after_same_side_arc:
                        tot_w = sum(max(1, a.end_time - a.start_time) for a in comp_arcs)
                        mean_x = sum(0.5 * (a.x_start + a.x_end) * max(1, a.end_time - a.start_time) for a in comp_arcs) / tot_w
                        x0 = float(a0.x_start)
                        if (cur_col == 0 and x0 >= 0.75 and mean_x >= 0.60) or (cur_col == 1 and x0 <= 0.25 and mean_x <= 0.40):
                            should_flip = True

            # General connected-component sightread & dual-arc orientation scorer (handles dual arcs, head chords, pre-arc taps, and chained handoffs)
            if not should_flip and not (from_fast_stream and len(comp_arcs) <= 2):
                t_min = comp_arcs[0].start_time
                t_max = max(a.end_time for a in comp_arcs)
                heads = [a for a in comp_arcs if (a.start_time - t_min) <= 25]
                # Never flip a dual-arc component whose entry head is already cleanly uncrossed (BLUE left, RED right)
                if len(heads) == 2 and heads[0].color != heads[1].color:
                    b0_h = heads[0] if heads[0].color == 0 else heads[1]
                    r0_h = heads[1] if b0_h is heads[0] else heads[0]
                    if b0_h.x_start <= r0_h.x_start - 0.25:
                        continue
                # Also identify every disconnected fresh chain head inside the component (e.g. touching opposite-color handoffs)
                chain_heads = [
                    a for a in comp_arcs
                    if not any(o is not a and _same_col_chain(o, a) for o in comp_arcs)
                ]

                def _score_comp(flip: bool) -> float:
                    sc = 0.0
                    # 1. Component entry head alignment
                    if len(heads) == 2 and heads[0].color != heads[1].color:
                        b_h = heads[0] if ((heads[0].color == 0) ^ flip) else heads[1]
                        r_h = heads[1] if b_h is heads[0] else heads[0]
                        if b_h.x_start <= r_h.x_start - 0.25:
                            sc += 4.5
                        elif b_h.x_start >= r_h.x_start + 0.25:
                            sc -= 4.5
                    elif len(heads) == 1:
                        h0 = heads[0]
                        c0 = (1 - h0.color) if flip else h0.color
                        h_xs = (
                            [_lane_to_x(tp.lane) for tp in taps if abs(tp.time - h0.start_time) <= 25]
                            + [_lane_to_x(h.lane) for h in holds if abs(h.start_time - h0.start_time) <= 25]
                            + [ax for t_at, ax, _ in arctap_triples if abs(t_at - h0.start_time) <= 25]
                        )
                        if h_xs:
                            mn = sum(h_xs) / len(h_xs)
                            if (c0 == 0 and h0.x_start <= mn - 0.20) or (c0 == 1 and h0.x_start >= mn + 0.20):
                                sc += 4.0
                            elif (c0 == 0 and h0.x_start >= mn + 0.20) or (c0 == 1 and h0.x_start <= mn - 0.20):
                                sc -= 4.0
                        else:
                            # Two consecutive solo same-side notes right before entry -> opposite free hand catches arc
                            prev2 = [
                                x for t_s, x in solo_inst_xy if 15 < (h0.start_time - t_s) <= 350
                            ][-2:]
                            if len(prev2) == 2 and all(x >= 0.55 for x in prev2):
                                sc += 2.0 if c0 == 0 else -2.0
                            elif len(prev2) == 2 and all(x <= 0.45 for x in prev2):
                                sc += 2.0 if c0 == 1 else -2.0
                            # Natural side of fresh head (lighter weight on long multi-segment dual components)
                            hw = 1.0 if len(comp_arcs) >= 6 else 1.5
                            if (c0 == 0 and h0.x_start <= 0.20) or (c0 == 1 and h0.x_start >= 0.80):
                                sc += hw
                            elif (c0 == 0 and h0.x_start >= 0.80) or (c0 == 1 and h0.x_start <= 0.20):
                                sc -= hw

                    # 1b. Secondary disconnected chain heads inside component (e.g. RED(0.00) -> BLUE(1.00) handoff or inverted mid-spawn)
                    head_ids = {id(h) for h in heads}
                    for ch in chain_heads:
                        if id(ch) in head_ids:
                            continue
                        cc_h = (1 - ch.color) if flip else ch.color
                        if ch.x_start <= 0.20 and ch.x_end <= 0.65:
                            sc += 1.2 if cc_h == 0 else -1.2
                        elif ch.x_start >= 0.80 and ch.x_end >= 0.35:
                            sc += 1.2 if cc_h == 1 else -1.2

                    # 2. Time-weighted dual-arc relative order & solo side alignment
                    for tg in range(t_min, t_max, 50):
                        act = [a for a in comp_arcs if a.start_time <= tg < a.end_time]
                        if len(act) == 2 and act[0].color != act[1].color:
                            b_a = act[0] if ((act[0].color == 0) ^ flip) else act[1]
                            r_a = act[1] if b_a is act[0] else act[0]
                            bx = evaluate_arc_position(b_a, float(tg))[0]
                            rx = evaluate_arc_position(r_a, float(tg))[0]
                            sc += 0.35 * max(-1.0, min(1.0, rx - bx))
                        elif len(act) == 1:
                            sa_1 = act[0]
                            cc_1 = (1 - sa_1.color) if flip else sa_1.color
                            ax_1 = evaluate_arc_position(sa_1, float(tg))[0]
                            sc += 0.08 * ((0.5 - ax_1) if cc_1 == 0 else (ax_1 - 0.5))

                    # 3. Accompanying holds overlapping arcs in component
                    for a_c in comp_arcs:
                        cc_a = (1 - a_c.color) if flip else a_c.color
                        for h_c in holds:
                            if min(a_c.end_time, h_c.end_time) - max(a_c.start_time, h_c.start_time) > 30:
                                tm_h = 0.5 * (max(a_c.start_time, h_c.start_time) + min(a_c.end_time, h_c.end_time))
                                ax_h = evaluate_arc_position(a_c, tm_h)[0]
                                hx_h = _lane_to_x(h_c.lane)
                                sc += 2.6 * ((hx_h - ax_h) if cc_a == 0 else (ax_h - hx_h))
                    return sc

                sk = _score_comp(False)
                sf = _score_comp(True)
                flip_thresh = 5.5 if self._preserve_cross_hand_at(t_min) else 2.2
                if sf > 0.5 and (sf - sk) >= flip_thresh:
                    should_flip = True

            if not should_flip:
                continue

            # Guard: never introduce an overlap or 0..25ms same-color teleport with any arc outside comp
            safe = True
            for idx in comp:
                a_in = solid_arcs[idx]
                nc = 1 - a_in.color
                for j in range(n):
                    if j in comp_set or solid_arcs[j].color != nc:
                        continue
                    a_out = solid_arcs[j]
                    if self._arcs_overlap(a_in, a_out, margin):
                        safe = False
                        break
                    dt_f = a_out.start_time - a_in.end_time
                    if -5 <= dt_f <= 25 and math.hypot(a_out.x_start - a_in.x_end, a_out.y_start - a_in.y_end) > 0.15:
                        safe = False
                        break
                    dt_b = a_in.start_time - a_out.end_time
                    if -5 <= dt_b <= 25 and math.hypot(a_in.x_start - a_out.x_end, a_in.y_start - a_out.y_end) > 0.15:
                        safe = False
                        break
                if not safe:
                    break
            if safe:
                flipped_slams: set[int] = set()
                for idx in comp:
                    a_in = solid_arcs[idx]
                    old_c = a_in.color
                    for s in slams:
                        if id(s) in flipped_slams or s.color != old_c:
                            continue
                        if (
                            (abs(s.start_time - a_in.end_time) <= 25 and math.hypot(s.x_start - a_in.x_end, s.y_start - a_in.y_end) <= 0.15)
                            or (abs(s.start_time - a_in.start_time) <= 25 and math.hypot(s.x_end - a_in.x_start, s.y_end - a_in.y_start) <= 0.15)
                        ):
                            s.color = 1 - s.color
                            flipped_slams.add(id(s))
                    a_in.color = 1 - old_c

        return items

    def _fix_container_hold_to_sky_arc_teleports(
        self,
        items: list,
        root_timings: Optional[list[TimingEvent]] = None,
    ) -> list:
        """Trim ground holds (by ~half beat) before same-hand or dual sky arcs so fingers don't teleport bottom->top in 0ms."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        local_timings = sorted([ev for ev in items if isinstance(ev, TimingEvent)], key=lambda x: x.time)
        timings = local_timings if local_timings else (root_timings or [TimingEvent(0, 150.0, 4.0)])

        sust_arcs = [
            ev for ev in items
            if isinstance(ev, ArcNote) and ev.is_solid and ev.end_time > ev.start_time
        ]
        existing_taps = {(ev.time, ev.lane) for ev in items if isinstance(ev, TapNote)}

        out: list = []
        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._fix_container_hold_to_sky_arc_teleports(ev.events, timings)
                out.append(ev)
                continue
            if not isinstance(ev, HoldNote) or ev.end_time <= ev.start_time or ev.lane not in (1, 2, 3, 4):
                out.append(ev)
                continue

            matches = []
            for a in sust_arcs:
                if a.y_start < 0.55 or not (-15 <= (a.start_time - ev.end_time) <= 75):
                    continue
                same_hand = (ev.lane in (1, 2) and a.color == 0) or (ev.lane in (3, 4) and a.color == 1)
                dual_arrival = any(
                    o is not a and o.color in (0, 1) and o.color != a.color and abs(o.start_time - a.start_time) <= 25
                    for o in sust_arcs
                )
                if same_hand or dual_arrival:
                    matches.append(a)

            if not matches:
                out.append(ev)
                continue

            t_arc = min(a.start_time for a in matches)
            bpm = abs(compute_bpm_at(timings, ev.end_time))
            if bpm < 30.0:
                bpm = 150.0
            beat_ms = 60000.0 / bpm
            release_gap = max(100, min(200, int(round(0.5 * beat_ms))))
            new_end = t_arc - release_gap
            min_hold_dur = max(90, int(round(0.35 * beat_ms)))
            if (new_end - ev.start_time) >= min_hold_dur:
                ev.end_time = new_end
                out.append(ev)
            elif not any(ln == ev.lane and abs(tt - ev.start_time) <= 15 for tt, ln in existing_taps):
                out.append(TapNote(time=ev.start_time, lane=ev.lane))
                existing_taps.add((ev.start_time, ev.lane))

        return _sort_container_items(out)

    def _arcaeaify_container_4k_streams(self, items: list) -> list:
        """Convert osu!mania 4K keyboard artifacts (fast jacks, 1234/4321 stairs, ultra-long pure-ground runs) into Arcaea 2-finger patterns."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        others: list = []
        taps: list[TapNote] = []
        holds: list[HoldNote] = []
        solid_arcs: list[ArcNote] = []
        sky_times: list[int] = []

        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._arcaeaify_container_4k_streams(ev.events)
                others.append(ev)
            elif isinstance(ev, TapNote):
                taps.append(ev)
            elif isinstance(ev, HoldNote):
                holds.append(ev)
                others.append(ev)
            elif isinstance(ev, ArcNote):
                if ev.is_solid:
                    solid_arcs.append(ev)
                    sky_times.extend([ev.start_time, ev.end_time])
                for at in ev.arctaps:
                    sky_times.append(at.time)
                others.append(ev)
            else:
                others.append(ev)

        if len(taps) < 3:
            return items

        taps.sort(key=lambda tp: (tp.time, tp.lane))
        sky_times.sort()
        margin = self.release_margin_ms
        chord_win = self.chord_window_ms

        def _is_chord_tap(idx: int) -> bool:
            t = taps[idx].time
            if idx > 0 and (t - taps[idx - 1].time) <= chord_win:
                return True
            if idx + 1 < len(taps) and (taps[idx + 1].time - t) <= chord_win:
                return True
            return any(abs(st - t) <= chord_win for st in sky_times)

        def _busy_lanes_at(t: int) -> set[int]:
            return {
                h.lane for h in holds
                if (h.start_time - chord_win) <= t < _effective_end(h.start_time, h.end_time, margin)
            }

        def _sustained_active_at(t: int) -> bool:
            if any((a.start_time - chord_win) <= t <= (a.end_time + chord_win) for a in solid_arcs if a.end_time > a.start_time):
                return True
            return any((h.start_time - chord_win) <= t < _effective_end(h.start_time, h.end_time, margin) for h in holds if h.end_time > h.start_time)

        # 1. Eliminate rapid single-note same-lane keyboard jacks (<= 105ms) and triple-jacks (<= 140ms)
        #    When allow_fast_jacks=True (e.g. 'jack_16th' pattern or jack-heavy reference .aff), preserve controlled 2-3 hit 16th stacks and only break 4+ spam jacks.
        for i in range(1, len(taps)):
            if taps[i].lane not in (1, 2, 3, 4) or _is_chord_tap(i) or _is_chord_tap(i - 1):
                continue
            dt = taps[i].time - taps[i - 1].time
            if self._allow_fast_jacks_at(taps[i].time):
                is_fast_jack = (
                    i >= 3
                    and taps[i].lane == taps[i - 1].lane == taps[i - 2].lane == taps[i - 3].lane
                    and 15 < (taps[i].time - taps[i - 1].time) <= 115
                    and 15 < (taps[i - 1].time - taps[i - 2].time) <= 115
                    and 15 < (taps[i - 2].time - taps[i - 3].time) <= 115
                )
                is_triple_mid = False
            else:
                is_fast_jack = taps[i].lane == taps[i - 1].lane and 15 < dt <= 105
                is_triple_mid = (
                    i + 1 < len(taps)
                    and not _is_chord_tap(i + 1)
                    and taps[i - 1].lane == taps[i].lane == taps[i + 1].lane
                    and (taps[i].time - taps[i - 1].time) <= 140
                    and (taps[i + 1].time - taps[i].time) <= 140
                )
            if not (is_fast_jack or is_triple_mid):
                continue
            cur_ln = taps[i].lane
            busy = _busy_lanes_at(taps[i].time)
            busy.add(cur_ln)
            next_ln = taps[i + 1].lane if (i + 1 < len(taps) and (taps[i + 1].time - taps[i].time) <= 105 and not is_triple_mid) else None
            prev2_ln = taps[i - 2].lane if (i >= 2 and (taps[i - 1].time - taps[i - 2].time) <= 160) else None
            # Prefer returning to prev2 (natural Arcaea 2-finger trill), else adjacent inward lane
            preferred = []
            if prev2_ln in (1, 2, 3, 4) and prev2_ln not in busy:
                preferred.append(prev2_ln)
            for cand in ({1: (2, 3, 4), 2: (3, 1, 4), 3: (2, 4, 1), 4: (3, 2, 1)}[cur_ln]):
                if cand not in busy and cand not in preferred:
                    preferred.append(cand)
            if next_ln is not None:
                non_next = [c for c in preferred if c != next_ln]
                if non_next:
                    preferred = non_next + [c for c in preferred if c == next_ln]
            if preferred:
                taps[i].lane = preferred[0]

        # 2. Lift selected taps inside fast 4K 1234/4321 stairs (<= 105ms) and ultra-long pure-ground fast runs (>= 12 taps)
        #    1-for-1 into clean sky ArcTaps (y=1.00) to produce ergonomic Arcaea L-R sky-ground alternations.
        lane_to_sky_x = {1: 0.00, 2: 0.35, 3: 0.65, 4: 1.00}
        lifted_indices: dict[int, float] = {}  # tap_idx -> sky x

        def _has_sky_between(t1: int, t2: int) -> bool:
            return any(t1 <= st <= t2 for st in sky_times)

        # 2a. Fast 4K keyboard stairs: 1-2-3-4 or 4-3-2-1 with all dt <= 105ms -> tap, arctap, tap, arctap
        k = 0
        while k + 3 < len(taps):
            seg = [taps[k + m] for m in range(4)]
            lanes4 = [s.lane for s in seg]
            dts3 = [seg[m + 1].time - seg[m].time for m in range(3)]
            if (
                lanes4 in ([1, 2, 3, 4], [4, 3, 2, 1])
                and all(15 < d <= 105 for d in dts3)
                and not _has_sky_between(seg[0].time, seg[3].time)
                and not any(_is_chord_tap(k + m) or _sustained_active_at(seg[m].time) for m in range(4))
            ):
                if lanes4 == [1, 2, 3, 4]:
                    lifted_indices[k + 1] = 0.25
                    lifted_indices[k + 3] = 0.75
                else:
                    lifted_indices[k + 1] = 0.75
                    lifted_indices[k + 3] = 0.25
                k += 4
            else:
                k += 1

        # 2b. Ultra-long pure-ground fast runs (>= 12 consecutive single taps, dt <= 135ms, no sustained/sky)
        run_indices: list[int] = []

        def _process_ground_run(idxs: list[int]) -> None:
            if len(idxs) < 12:
                return
            # Leave opening 6 taps grounded, then insert 4-tap sky-ground alternating bursts every 8 taps
            # using ergonomic left/right lane split (ground left 1/2 <-> sky right 0.65/1.00, alternating side each phrase)
            phrase = 0
            pos = 6
            while pos + 3 < len(idxs):
                sky_on_right = (phrase % 2 == 0)
                for off in range(4):
                    ti = idxs[pos + off]
                    if ti in lifted_indices:
                        continue
                    if off % 2 == 1:
                        # Sky ArcTap on one side
                        t_ln = taps[ti].lane
                        sx = lane_to_sky_x.get(t_ln, 0.50)
                        if sky_on_right and sx < 0.50:
                            sx = 0.75 if t_ln == 2 else 1.00
                        elif not sky_on_right and sx > 0.50:
                            sx = 0.25 if t_ln == 3 else 0.00
                        lifted_indices[ti] = sx
                    else:
                        # Ground Tap on opposite side for clean 2-finger L-R alternation
                        if sky_on_right and taps[ti].lane > 2:
                            taps[ti].lane = 2 if (off == 0) else 1
                        elif not sky_on_right and taps[ti].lane < 3:
                            taps[ti].lane = 3 if (off == 0) else 4
                        # Avoid introducing a fast same-lane jack right at the phrase entry
                        if off == 0 and pos > 0:
                            prev_g = taps[idxs[pos - 1]]
                            if (ti - 1) not in lifted_indices and taps[ti].lane == prev_g.lane and (taps[ti].time - prev_g.time) <= 105:
                                taps[ti].lane = (1 if taps[ti].lane == 2 else 2) if sky_on_right else (4 if taps[ti].lane == 3 else 3)
                phrase += 1
                pos += 8

        for idx in range(len(taps)):
            tp = taps[idx]
            if tp.lane not in (1, 2, 3, 4) or _is_chord_tap(idx) or _sustained_active_at(tp.time):
                _process_ground_run(run_indices)
                run_indices = []
                continue
            if run_indices:
                prev_tp = taps[run_indices[-1]]
                if (tp.time - prev_tp.time) > 135 or _has_sky_between(prev_tp.time, tp.time):
                    _process_ground_run(run_indices)
                    run_indices = [idx]
                else:
                    run_indices.append(idx)
            else:
                run_indices = [idx]
        _process_ground_run(run_indices)

        # Build final taps + synthetic standalone sky ArcTaps (1-for-1, preserving exact combo & 2-finger budget)
        kept_taps: list[TapNote] = []
        added_skylines: list[ArcNote] = []
        for idx, tp in enumerate(taps):
            if idx in lifted_indices:
                sx = round(float(lifted_indices[idx]), 2)
                added_skylines.append(
                    ArcNote(
                        start_time=tp.time,
                        end_time=tp.time + 1,
                        x_start=sx,
                        x_end=sx,
                        easing="s",
                        y_start=1.00,
                        y_end=1.00,
                        color=0,
                        sfx="none",
                        arc_type="true",
                        arctaps=[ArcTap(time=tp.time)],
                    )
                )
            else:
                kept_taps.append(tp)

        return _sort_container_items(others + kept_taps + added_skylines)

    def _enforce_container_two_finger(self, items: list) -> list:
        """Enforce <= max_fingers simultaneous demand (no extra notes during 2 arcs, 2 holds, or 1 arc + 1 hold)."""
        if any(getattr(sub, "sc_type", None) == "hidegroup" for sub in items):
            return items

        margin = self.release_margin_ms
        chord_win = self.chord_window_ms
        max_f = self.max_fingers

        passthrough: list = []
        taps: list[TapNote] = []
        holds: list[HoldNote] = []
        solid_sustained: list[ArcNote] = []
        solid_slams: list[ArcNote] = []
        skyline_with_arctaps: list[ArcNote] = []

        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    ev.events = self._enforce_container_two_finger(ev.events)
                passthrough.append(ev)
            elif isinstance(ev, TapNote):
                taps.append(ev)
            elif isinstance(ev, HoldNote):
                if ev.end_time > ev.start_time:
                    holds.append(ev)
                else:
                    taps.append(TapNote(time=ev.start_time, lane=ev.lane))
            elif isinstance(ev, ArcNote):
                if ev.is_solid:
                    dur = ev.end_time - ev.start_time
                    if dur < 0:
                        continue
                    if self.max_solid_arc_ms is not None and dur > self.max_solid_arc_ms:
                        continue
                    if dur == 0:
                        solid_slams.append(ev)
                    else:
                        solid_sustained.append(ev)
                elif ev.arctaps:
                    skyline_with_arctaps.append(ev)
                else:
                    passthrough.append(ev)
            else:
                passthrough.append(ev)

        # Pass 1: Keep <= max_fingers simultaneous sustained objects (solid arcs prioritized over holds at ties;
        # a long hold already held >= 200ms is cleanly released at an incoming arc's start_time rather than dropping the arc).
        sust_candidates: list[tuple[int, int, int, str, object]] = []
        for a in solid_sustained:
            sust_candidates.append((a.start_time, 0, -(a.end_time - a.start_time), "arc", a))
        for h in holds:
            sust_candidates.append((h.start_time, 1, -(h.end_time - h.start_time), "hold", h))
        sust_candidates.sort(key=lambda x: (x[0], x[1], x[2]))

        kept_arcs: list[ArcNote] = []
        kept_holds: list[HoldNote] = []

        def _active_sust(t_ms: int, *, ignore_color: Optional[int] = None) -> tuple[dict[int, ArcNote], list[HoldNote]]:
            act_arcs: dict[int, ArcNote] = {}
            for ka in kept_arcs:
                if ignore_color is not None and ka.color == ignore_color:
                    continue
                if ka.start_time <= t_ms < _effective_end(ka.start_time, ka.end_time, margin):
                    act_arcs[ka.color] = ka
            act_holds = [
                kh for kh in kept_holds if kh.start_time <= t_ms < _effective_end(kh.start_time, kh.end_time, margin)
            ]
            return act_arcs, act_holds

        for _, _, _, kind, obj in sust_candidates:
            if kind == "arc":
                a: ArcNote = obj  # type: ignore[assignment]
                # Ensure no overlapping same-color solid arc segments
                dup_same_color = False
                for ka in kept_arcs:
                    if ka.color == a.color and ka.start_time <= a.start_time < ka.end_time:
                        if (a.start_time - ka.start_time) >= 10:
                            nx, ny = evaluate_arc_position(ka, float(a.start_time))
                            ka.end_time = a.start_time
                            ka.x_end = round(nx, 2)
                            ka.y_end = round(ny, 2)
                        else:
                            dup_same_color = True
                            break
                if dup_same_color:
                    continue

                act_arcs, act_holds = _active_sust(a.start_time, ignore_color=a.color)
                while (len(act_arcs) + len(act_holds)) >= max_f and act_holds:
                    # Prefer releasing a hold that started simultaneously (<= chord_win) or has been held >= 200ms
                    simul = [kh for kh in act_holds if (a.start_time - kh.start_time) <= chord_win]
                    if simul:
                        drop_h = simul[0]
                        kept_holds.remove(drop_h)
                        act_holds.remove(drop_h)
                        continue
                    trimmable = [kh for kh in act_holds if (a.start_time - kh.start_time) >= 200]
                    if trimmable:
                        trimmable.sort(key=lambda kh: a.start_time - kh.start_time, reverse=True)
                        trim_h = trimmable[0]
                        trim_h.end_time = a.start_time
                        act_holds.remove(trim_h)
                        continue
                    break

                if (len(act_arcs) + len(act_holds)) < max_f:
                    kept_arcs.append(a)
            else:
                h: HoldNote = obj  # type: ignore[assignment]
                act_arcs, act_holds = _active_sust(h.start_time)
                if (len(act_arcs) + len(act_holds)) < max_f:
                    kept_holds.append(h)

        # Pass 2: Enforce finger budget on instant notes (TapNote, ArcTap, and standalone 0-ms slams)
        def _sust_at_instant(t_ms: int) -> tuple[dict[int, ArcNote], list[HoldNote]]:
            act_arcs: dict[int, ArcNote] = {}
            for ka in kept_arcs:
                if (ka.start_time - chord_win) <= t_ms <= (ka.end_time + chord_win):
                    act_arcs[ka.color] = ka
            act_holds = [
                kh
                for kh in kept_holds
                if (kh.start_time - chord_win) <= t_ms < _effective_end(kh.start_time, kh.end_time, margin)
            ]
            return act_arcs, act_holds

        kept_slams: list[ArcNote] = []
        # Each instant item: (time_ms, x_pos, dim_kind, payload_tag, payload)
        # dim_kind: "G" (ground tap), "S" (sky arctap), "SL" (standalone slam)
        instant_pool: list[tuple[int, float, str, object]] = []

        for tp in taps:
            # Never allow a tap on a lane occupied by an active hold
            if any(
                kh.lane == tp.lane
                and (kh.start_time - chord_win) <= tp.time < _effective_end(kh.start_time, kh.end_time, margin)
                for kh in kept_holds
            ):
                continue
            instant_pool.append((tp.time, _lane_to_x(tp.lane), "G", tp))

        for tr_idx, tr in enumerate(skyline_with_arctaps):
            for at_idx, at in enumerate(tr.arctaps):
                ax, _ = evaluate_arc_position(tr, float(at.time))
                instant_pool.append((at.time, ax, "S", (tr_idx, at_idx)))

        for sl in solid_slams:
            attached = any(
                ka.color == sl.color
                and (abs(sl.start_time - ka.end_time) <= margin or abs(sl.start_time - ka.start_time) <= margin)
                for ka in kept_arcs
            )
            if attached:
                kept_slams.append(sl)
            else:
                instant_pool.append((sl.start_time, 0.5 * (sl.x_start + sl.x_end), "SL", sl))

        instant_pool.sort(key=lambda x: (x[0], 0 if x[2] == "G" else (1 if x[2] == "S" else 2), x[1]))

        kept_taps: list[TapNote] = []
        kept_arctap_keys: set[tuple[int, int]] = set()

        def _accept_instant(entry: tuple[int, float, str, object]) -> None:
            _, _, dim_k, payload = entry
            if dim_k == "G":
                kept_taps.append(payload)  # type: ignore[arg-type]
            elif dim_k == "S":
                kept_arctap_keys.add(payload)  # type: ignore[arg-type]
            else:
                kept_slams.append(payload)  # type: ignore[arg-type]

        i = 0
        n_inst = len(instant_pool)
        while i < n_inst:
            j = i + 1
            while j < n_inst and (instant_pool[j][0] - instant_pool[i][0]) <= chord_win:
                j += 1
            cluster = instant_pool[i:j]
            i = j

            # Evaluate worst-case sustained occupancy across the cluster span
            worst_arcs: dict[int, ArcNote] = {}
            worst_holds: list[HoldNote] = []
            max_used_sust = 0
            for t_probe in {cluster[0][0], cluster[-1][0]}:
                aa, ah = _sust_at_instant(t_probe)
                cnt = len(aa) + len(ah)
                if cnt >= max_used_sust:
                    max_used_sust = cnt
                    worst_arcs, worst_holds = aa, ah

            free_fingers = max(0, max_f - max_used_sust)
            if free_fingers == 0:
                continue
            if len(cluster) <= free_fingers:
                for entry in cluster:
                    _accept_instant(entry)
                continue

            if free_fingers == 1:
                t_c0 = cluster[0][0]
                occ_xs = [
                    evaluate_arc_position(ka, float(min(ka.end_time, max(ka.start_time, t_c0))))[0]
                    for ka in worst_arcs.values()
                ] + [_lane_world_x(kh.lane) for kh in worst_holds]
                if occ_xs:
                    best = max(
                        cluster,
                        key=lambda e: (
                            0 if e[2] == "SL" else 1,
                            min(
                                abs((_lane_world_x(e[3].lane) if e[2] == "G" else e[1]) - ox)
                                for ox in occ_xs
                            ),
                            -e[0],
                        ),
                    )
                else:
                    best = cluster[0]
                _accept_instant(best)
            else:
                # Choose best pair (or top free_fingers): prefer 1 ground + 1 sky diagonal chord, then widest X spread
                if free_fingers == 2:
                    best_pair = (cluster[0], cluster[1])
                    best_score = (-1, -1, -1.0)
                    for p in range(len(cluster)):
                        for q in range(p + 1, len(cluster)):
                            ep, eq = cluster[p], cluster[q]
                            non_slam = (0 if ep[2] == "SL" else 1) + (0 if eq[2] == "SL" else 1)
                            mixed_dim = 1 if {ep[2], eq[2]} == {"G", "S"} else 0
                            spread = abs(ep[1] - eq[1])
                            sc = (non_slam, mixed_dim, spread)
                            if sc > best_score:
                                best_score = sc
                                best_pair = (ep, eq)
                    _accept_instant(best_pair[0])
                    _accept_instant(best_pair[1])
                else:
                    for entry in cluster[:free_fingers]:
                        _accept_instant(entry)

        kept_skylines: list[ArcNote] = []
        for tr_idx, tr in enumerate(skyline_with_arctaps):
            filtered_ats = [
                at for at_idx, at in enumerate(tr.arctaps) if (tr_idx, at_idx) in kept_arctap_keys
            ]
            if filtered_ats:
                tr.arctaps = filtered_ats
                kept_skylines.append(tr)
            # Drop now-empty void traces so no stray zero-PM floating trace remains

        return _sort_container_items(passthrough + kept_taps + kept_holds + kept_arcs + kept_slams + kept_skylines)

    def _limit_timinggroups(self, chart: AffChart) -> AffChart:
        """Flatten excess timinggroups beyond max_timinggroups_per_minute to keep charts clean."""
        dur_min = max(1.0, chart.max_time_ms() / 60000.0)
        max_tgs = max(1, int(round(self.max_timinggroups_per_minute * dur_min)))
        kept_tgs = 0
        new_events = []
        for ev in chart.events:
            if isinstance(ev, TimingGroup):
                if kept_tgs < max_tgs:
                    new_events.append(ev)
                    kept_tgs += 1
                else:
                    # Unwrap excess timinggroup events into root (dropping nested timing overrides)
                    for sub in ev.events:
                        if not isinstance(sub, TimingEvent):
                            new_events.append(sub)
            else:
                new_events.append(ev)
        chart.events = new_events
        return chart


def clean_aff_chart(
    chart: AffChart,
    *,
    max_solid_arc_ms: Optional[int] = 12000,
    max_hold_ms: Optional[int] = 6000,
    dedupe_arctaps: bool = True,
    fix_ground_arctaps: bool = True,
    clean_holds: bool = True,
    polish_arcs: bool = True,
    max_arc_stitch_gap_ms: int = 65,
    unify_single_arc_colors: bool = True,
    repair_arc_teleports: bool = True,
    fix_arc_tap_collisions: bool = True,
    fix_one_hand_bursts: bool = True,
    optimize_hand_order: bool = True,
    fix_sightread_arc_colors: bool = True,
    audio_active_end_ms: Optional[int] = None,
    target_rating: Optional[float] = None,
    arcaeaify_4k_streams: bool = True,
    allow_fast_jacks: bool = False,
    preserve_cross_hand: bool = False,
    allow_fast_jack_spans: Optional[list[tuple[int, int]]] = None,
    preserve_cross_hand_spans: Optional[list[tuple[int, int]]] = None,
    preserve_fast_stream_spans: Optional[list[tuple[int, int]]] = None,
    enforce_two_finger: bool = True,
    max_fingers: int = 2,
    release_margin_ms: int = 15,
    chord_window_ms: int = 10,
) -> AffChart:
    """Clean an existing parsed AffChart (silence tail, ArcTap, zombie holds, mystery traces/slams, arc continuity/color/teleports, collisions, 1-hand ergonomics, rating safety moderation, hand order, sightread colors, 4K streams, and 2-finger rules)."""
    pp = AffPostprocessor(
        max_solid_arc_ms=max_solid_arc_ms,
        max_hold_ms=max_hold_ms,
        dedupe_arctaps=dedupe_arctaps,
        fix_ground_arctaps=fix_ground_arctaps,
        clean_holds=clean_holds,
        polish_arcs=polish_arcs,
        max_arc_stitch_gap_ms=max_arc_stitch_gap_ms,
        unify_single_arc_colors=unify_single_arc_colors,
        repair_arc_teleports=repair_arc_teleports,
        fix_arc_tap_collisions=fix_arc_tap_collisions,
        fix_one_hand_bursts=fix_one_hand_bursts,
        optimize_hand_order=optimize_hand_order,
        fix_sightread_arc_colors=fix_sightread_arc_colors,
        audio_active_end_ms=audio_active_end_ms,
        target_rating=target_rating,
        arcaeaify_4k_streams=arcaeaify_4k_streams,
        allow_fast_jacks=allow_fast_jacks,
        preserve_cross_hand=preserve_cross_hand,
        allow_fast_jack_spans=allow_fast_jack_spans,
        preserve_cross_hand_spans=preserve_cross_hand_spans,
        preserve_fast_stream_spans=preserve_fast_stream_spans,
        enforce_two_finger=enforce_two_finger,
        max_fingers=max_fingers,
        release_margin_ms=release_margin_ms,
        chord_window_ms=chord_window_ms,
    )
    return pp.clean_chart(chart)


def export_clean_arccreate_chart(
    output_dir: str | Path,
    aff_text: str,
    audio_src_path: str | Path,
    *,
    diff_filename: str = "2.aff",
) -> Path:
    """Write ONLY the files required by ArcCreate (.aff + audio) into output_dir."""
    out_dir = Path(output_dir)
    if out_dir.exists():
        # Ensure no stale logs or extra temp files remain in the output chart folder
        for p in out_dir.iterdir():
            if p.is_file() or p.is_symlink():
                p.unlink()
            elif p.is_dir():
                shutil.rmtree(p)
    out_dir.mkdir(parents=True, exist_ok=True)

    aff_out = out_dir / diff_filename
    with open(aff_out, "w", encoding="utf-8") as f:
        f.write(aff_text)

    src_audio = Path(audio_src_path)
    audio_dst = out_dir / f"base{src_audio.suffix.lower()}"
    shutil.copy2(src_audio, audio_dst)
    return out_dir


def _split_playable_items_outside_span(
    items: list,
    start_ms: int,
    end_ms: int,
) -> tuple[list, Optional[int]]:
    """Remove playable notes inside [start_ms, end_ms), cleanly splitting crossing holds/arcs at exact boundaries."""
    kept: list = []
    first_suffix_t: Optional[int] = None

    def _note_suffix(t: int) -> None:
        nonlocal first_suffix_t
        if t >= end_ms and (first_suffix_t is None or t < first_suffix_t):
            first_suffix_t = t

    for ev in items:
        if isinstance(ev, TimingGroup):
            if ev.is_noinput:
                kept.append(copy.deepcopy(ev))
            else:
                sub_kept, sub_suf = _split_playable_items_outside_span(ev.events, start_ms, end_ms)
                if sub_suf is not None:
                    _note_suffix(sub_suf)
                kept.append(TimingGroup(attributes=ev.attributes, events=sub_kept))
        elif isinstance(ev, TapNote):
            if ev.time < start_ms:
                kept.append(copy.deepcopy(ev))
            elif ev.time >= end_ms:
                kept.append(copy.deepcopy(ev))
                _note_suffix(ev.time)
        elif isinstance(ev, HoldNote):
            if ev.end_time <= start_ms:
                kept.append(copy.deepcopy(ev))
            elif ev.start_time >= end_ms:
                kept.append(copy.deepcopy(ev))
                _note_suffix(ev.start_time)
            else:
                if ev.start_time < start_ms and (start_ms - ev.start_time) >= 30:
                    kept.append(HoldNote(start_time=ev.start_time, end_time=start_ms, lane=ev.lane))
                if ev.end_time > end_ms and (ev.end_time - end_ms) >= 30:
                    kept.append(HoldNote(start_time=end_ms, end_time=ev.end_time, lane=ev.lane))
                    _note_suffix(end_ms)
        elif isinstance(ev, ArcNote):
            if ev.is_solid:
                if ev.end_time <= start_ms:
                    kept.append(copy.deepcopy(ev))
                elif ev.start_time >= end_ms:
                    kept.append(copy.deepcopy(ev))
                    _note_suffix(ev.start_time)
                else:
                    if ev.start_time < start_ms and (start_ms - ev.start_time) >= 20:
                        x0, y0 = evaluate_arc_position(ev, start_ms)
                        kept.append(
                            ArcNote(
                                start_time=ev.start_time,
                                end_time=start_ms,
                                x_start=ev.x_start,
                                x_end=round(float(x0), 2),
                                easing="s" if ev.easing != "s" else ev.easing,
                                y_start=ev.y_start,
                                y_end=round(float(y0), 2),
                                color=ev.color,
                                sfx=ev.sfx,
                                arc_type=ev.arc_type,
                                smoothness=ev.smoothness,
                                arctaps=[],
                            )
                        )
                    if ev.end_time > end_ms and (ev.end_time - end_ms) >= 20:
                        x1, y1 = evaluate_arc_position(ev, end_ms)
                        kept.append(
                            ArcNote(
                                start_time=end_ms,
                                end_time=ev.end_time,
                                x_start=round(float(x1), 2),
                                x_end=ev.x_end,
                                easing="s" if ev.easing != "s" else ev.easing,
                                y_start=round(float(y1), 2),
                                y_end=ev.y_end,
                                color=ev.color,
                                sfx=ev.sfx,
                                arc_type=ev.arc_type,
                                smoothness=ev.smoothness,
                                arctaps=[],
                            )
                        )
                        _note_suffix(end_ms)
            else:
                # Skyline / trace arc: preserve visual-only traces and arctaps outside [start_ms, end_ms)
                if not ev.arctaps:
                    kept.append(copy.deepcopy(ev))
                else:
                    pre_ats = [copy.deepcopy(at) for at in ev.arctaps if at.time < start_ms]
                    suf_ats = [copy.deepcopy(at) for at in ev.arctaps if at.time >= end_ms]
                    if pre_ats:
                        c_pre = copy.deepcopy(ev)
                        c_pre.arctaps = pre_ats
                        kept.append(c_pre)
                    if suf_ats:
                        c_suf = copy.deepcopy(ev)
                        c_suf.arctaps = suf_ats
                        kept.append(c_suf)
                        _note_suffix(min(at.time for at in suf_ats))
        else:
            # TimingEvent, CameraEvent, SceneControlEvent, FlickEvent preserved untouched
            kept.append(copy.deepcopy(ev))

    return kept, first_suffix_t


def extract_prefix_subchart(
    base_chart: AffChart,
    window_start_ms: int,
    cutoff_ms: int,
) -> AffChart:
    """Extract playable notes inside [window_start_ms, cutoff_ms) from an existing AffChart for inpaint lookback conditioning."""
    s_ms = max(0, int(window_start_ms))
    e_ms = max(s_ms, int(cutoff_ms))
    sub_events: list = [copy.deepcopy(t) for t in base_chart.root_timings()]

    def _collect(items: list) -> None:
        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    _collect(ev.events)
            elif isinstance(ev, TapNote):
                if s_ms <= ev.time < e_ms:
                    sub_events.append(copy.deepcopy(ev))
            elif isinstance(ev, HoldNote):
                if ev.end_time > s_ms and ev.start_time < e_ms:
                    cs = max(s_ms, ev.start_time)
                    ce = min(e_ms, ev.end_time)
                    if ce - cs >= 20:
                        sub_events.append(HoldNote(start_time=cs, end_time=ce, lane=ev.lane))
            elif isinstance(ev, ArcNote):
                if ev.is_solid:
                    if ev.end_time > s_ms and ev.start_time < e_ms:
                        cs = max(s_ms, ev.start_time)
                        ce = min(e_ms, ev.end_time)
                        if ce > cs or (ev.start_time == ev.end_time and s_ms <= ev.start_time < e_ms):
                            xs, ys = evaluate_arc_position(ev, cs) if cs > ev.start_time else (ev.x_start, ev.y_start)
                            xe, ye = evaluate_arc_position(ev, ce) if ce < ev.end_time else (ev.x_end, ev.y_end)
                            sub_events.append(
                                ArcNote(
                                    start_time=cs,
                                    end_time=ce,
                                    x_start=round(float(xs), 2),
                                    x_end=round(float(xe), 2),
                                    easing="s" if (cs > ev.start_time or ce < ev.end_time) else ev.easing,
                                    y_start=round(float(ys), 2),
                                    y_end=round(float(ye), 2),
                                    color=ev.color,
                                    sfx=ev.sfx,
                                    arc_type=ev.arc_type,
                                    smoothness=ev.smoothness,
                                    arctaps=[],
                                )
                            )
                elif ev.arctaps:
                    kept_ats = [copy.deepcopy(at) for at in ev.arctaps if s_ms <= at.time < e_ms]
                    if kept_ats:
                        c_sky = copy.deepcopy(ev)
                        c_sky.arctaps = kept_ats
                        sub_events.append(c_sky)

    _collect(base_chart.events)
    return AffChart(header=copy.deepcopy(base_chart.header), events=_sort_container_items(sub_events))


def splice_inpainted_chart(
    base_chart: AffChart,
    infill_chart: AffChart,
    start_ms: int,
    end_ms: int,
    *,
    seam_guard_ms: int = 20,
) -> tuple[AffChart, str]:
    """Splice newly generated infill notes strictly inside [start_ms, end_ms) into base_chart with clean boundary seams."""
    s_ms = max(0, int(start_ms))
    e_ms = int(end_ms)
    if e_ms <= s_ms:
        raise ValueError(f"inpaint end_ms ({e_ms}) must be > start_ms ({s_ms})")

    kept_events, first_suffix_t = _split_playable_items_outside_span(base_chart.events, s_ms, e_ms)
    # Guard only against collision with the earliest preserved suffix note at/after end_ms
    infill_hi = e_ms
    if first_suffix_t is not None and (first_suffix_t - e_ms) < seam_guard_ms:
        infill_hi = max(s_ms + 20, first_suffix_t - seam_guard_ms)

    infill_items: list = []

    def _collect_infill(items: list) -> None:
        for ev in items:
            if isinstance(ev, TimingGroup):
                if not ev.is_noinput:
                    _collect_infill(ev.events)
            elif isinstance(ev, TapNote):
                if s_ms <= ev.time < infill_hi:
                    infill_items.append(copy.deepcopy(ev))
            elif isinstance(ev, HoldNote):
                if ev.start_time >= s_ms and ev.start_time < infill_hi:
                    ce = min(ev.end_time, infill_hi)
                    if ce - ev.start_time >= 30:
                        infill_items.append(HoldNote(start_time=ev.start_time, end_time=ce, lane=ev.lane))
            elif isinstance(ev, ArcNote):
                if ev.is_solid:
                    if ev.start_time >= s_ms and ev.start_time < infill_hi:
                        if ev.end_time <= infill_hi:
                            infill_items.append(copy.deepcopy(ev))
                        else:
                            ce = infill_hi
                            if ce - ev.start_time >= 20:
                                xe, ye = evaluate_arc_position(ev, ce)
                                infill_items.append(
                                    ArcNote(
                                        start_time=ev.start_time,
                                        end_time=ce,
                                        x_start=ev.x_start,
                                        x_end=round(float(xe), 2),
                                        easing="s" if ev.easing != "s" else ev.easing,
                                        y_start=ev.y_start,
                                        y_end=round(float(ye), 2),
                                        color=ev.color,
                                        sfx=ev.sfx,
                                        arc_type=ev.arc_type,
                                        smoothness=ev.smoothness,
                                        arctaps=[],
                                    )
                                )
                elif ev.arctaps:
                    valid_ats = [copy.deepcopy(at) for at in ev.arctaps if s_ms <= at.time < infill_hi]
                    if valid_ats:
                        c_sky = copy.deepcopy(ev)
                        c_sky.arctaps = valid_ats
                        infill_items.append(c_sky)

    _collect_infill(infill_chart.events)

    merged_chart = AffChart(
        header=copy.deepcopy(base_chart.header),
        events=_sort_container_items(kept_events + infill_items),
    )
    return merged_chart, serialize_aff(merged_chart)
