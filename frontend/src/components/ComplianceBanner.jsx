export default function ComplianceBanner({ compliance }) {
  if (!compliance) return null;
  const compliant = compliance.compliant;

  return (
    <section
      aria-live="polite"
      className={`rounded-2xl border p-5 ${
        compliant
          ? "border-emerald-400/30 bg-emerald-400/10"
          : "border-red-400/30 bg-red-500/10"
      }`}
    >
      <div className="flex items-start gap-4">
        <span
          className={`grid h-11 w-11 shrink-0 place-items-center rounded-xl text-lg font-bold ${
            compliant ? "bg-emerald-400/15 text-emerald-300" : "bg-red-400/15 text-red-300"
          }`}
        >
          {compliant ? "✓" : "!"}
        </span>
        <div className="min-w-0">
          <h2 className={`text-xl font-bold ${compliant ? "text-emerald-200" : "text-red-200"}`}>
            {compliant ? "Compliant" : "Violation detected"}
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            {compliance.persons} {compliance.persons === 1 ? "person" : "persons"} detected
          </p>
          {!compliant && compliance.details?.length > 0 ? (
            <ul className="mt-3 space-y-1.5 text-sm text-red-100">
              {compliance.details
                .filter((person) => person.missing.length > 0)
                .map((person) => (
                  <li key={person.person_index}>
                    Person {person.person_index + 1}: missing{" "}
                    {person.missing.map((item) => item.replaceAll("_", " ")).join(", ")}
                  </li>
                ))}
            </ul>
          ) : !compliant ? (
            <p className="mt-3 text-sm text-red-100">
              Detected violation classes: {compliance.violations.join(", ") || "unknown"}
            </p>
          ) : (
            <p className="mt-3 text-sm text-emerald-100">
              No PPE violation classes were associated with detected workers.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}
