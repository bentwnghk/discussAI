/** Shared display labels for the dashboard's tables. */

/** "4A", or "Form 4 · 4A" when the class carries a form label. */
export function classLabel(clazz: { name: string; form: string | null }): string {
  return clazz.form ? `${clazz.form} · ${clazz.name}` : clazz.name;
}
