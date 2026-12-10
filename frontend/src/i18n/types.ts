/** Supported UI languages. Extend by adding a code here, shipping
 *  a matching `backend/locales/<resource>.<code>.json`, and extending
 *  the switcher button labels in `App.tsx`. */
export type Lang = "en" | "ja";

/** A string that may be localized. Accepts:
 *   - a plain `string` (back-compat / single-language content), OR
 *   - an object keyed by language code, e.g. `{en: "...", ja: "..."}`.
 *
 *  Resolve with `pick(value, lang)` — never index-access `value["ja"]`
 *  directly, because `value` might be a plain string.
 */
export type LocalizedString =
  | string
  | ({ [K in Lang]?: string } & { [key: string]: string | undefined });
