export function preview(draws, chosen) {
  const sorted = [...draws].sort((a, b) => a.issue - b.issue);
  const last = Math.max(0, ...chosen);
  const holes = sorted.filter(
    (r) => r.issue < last && !chosen.includes(r.issue),
  );
  const remaining = sorted.filter((r) => r.issue > last);
  const affected = chosen.filter((i) => holes.some((h) => h.issue < i)).length;
  return { holes, remaining, affected };
}
export function dependent(factors, pairs, selected) {
  return selected.filter((i) => pairs[i].every((f) => factors.includes(f)));
}
export function includesDate(r, query, start, end) {
  return (
    (!query ||
      String(r.issue).padStart(5, "0").includes(query) ||
      r.day.includes(query)) &&
    (!start || r.day >= start) &&
    (!end || r.day <= end)
  );
}
