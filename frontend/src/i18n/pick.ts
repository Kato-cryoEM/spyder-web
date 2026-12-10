import type { Lang, LocalizedString } from "./types";

/** Resolve a `LocalizedString` to a plain string for the current `lang`.
 *
 *  Fallback order: `lang` → `"en"` → any other language present → `""`.
 *
 *  A plain-string input returns as-is, which keeps legacy content working
 *  while mixed-language JSON is still being migrated.
 */
export function pick(value: LocalizedString | undefined | null, lang: Lang): string {
  if (value == null) return "";
  if (typeof value === "string") return value;
  if (typeof value === "object") {
    const direct = value[lang];
    if (typeof direct === "string" && direct) return direct;
    const en = value.en;
    if (typeof en === "string" && en) return en;
    // Last-resort: first non-empty string in the object. Prevents a rogue
    // `{ fr: "..." }` payload from rendering an empty UI.
    for (const v of Object.values(value)) {
      if (typeof v === "string" && v) return v;
    }
  }
  return "";
}
