# design.md — Visual Design System

Direction: **calm, clinical, trustworthy**. This is a security tool for hospital data stewards, so it should feel precise, quiet and readable. Risk colors are reserved for risk meaning only.

## 1. Theme
Light mode is the default (clinical and print-friendly). An optional dark variant is listed in section 2.

## 2. Color Palette

### Brand & surfaces (light)
| Token | Hex | Use |
|-------|-----|-----|
| `--primary` | `#0F766E` | Primary buttons, links, active nav (deep teal) |
| `--primary-hover` | `#115E59` | Hover/pressed |
| `--primary-soft` | `#CCFBF1` | Selected row, subtle highlights |
| `--navy` | `#0B2545` | Headings, sidebar background |
| `--bg` | `#F7FAFC` | App background |
| `--surface` | `#FFFFFF` | Cards, tables |
| `--border` | `#E2E8F0` | Dividers, card borders |
| `--text` | `#0F172A` | Body text |
| `--text-muted` | `#64748B` | Secondary text, captions |

### Risk semantics (use only for risk/status)
| Token | Hex | Meaning | Score band (default τ=0.6) |
|-------|-----|---------|------|
| `--risk-low` | `#16A34A` | Clean / verified | R < 0.40 |
| `--risk-mid` | `#D97706` | Watch / borderline | 0.40 ≤ R < τ |
| `--risk-high` | `#DC2626` | Quarantined | R ≥ τ or hard rule |
| `--info` | `#2563EB` | Neutral info, overrides |  |
| `--override` | `#7C3AED` | Admin-overridden record badge |  |

Band edges follow the user's τ slider. Never rely on color alone: always pair it with a text label or icon (accessibility).

### Detector series colors (charts)
| Detector | Hex |
|----------|-----|
| Isolation Forest | `#0EA5E9` |
| Autoencoder | `#8B5CF6` |
| Clinical rules | `#F59E0B` |
| Ensemble R(x) | `#0F766E` |

### Dark variant (optional)
`bg #0B1220`, `surface #111B2E`, `border #1F2A44`, `text #E5EDF7`, `muted #94A3B8`, `primary #2DD4BF`. Keep the risk colors but use 10% lighter tints for contrast.

Contrast: body text on surface ≥ 7:1, muted text ≥ 4.5:1, all buttons ≥ 4.5:1.

## 3. Typography
| Role | Font | Weight | Size |
|------|------|--------|------|
| Headings | **Inter** | 600–700 | H1 28 / H2 22 / H3 18 px |
| Body / UI | **Inter** | 400–500 | 15 px (line-height 1.55) |
| Numbers, IDs, tags, code | **JetBrains Mono** | 400–500 | 13 px |
| Captions / table meta | Inter | 400 | 12–13 px, `--text-muted` |

- Use tabular numerals (`font-feature-settings: "tnum"`) in tables and metric cards.
- Fallback stack: `Inter, system-ui, -apple-system, "Segoe UI", Roboto, sans-serif`; mono: `"JetBrains Mono", ui-monospace, Consolas, monospace`.
- Sentence case everywhere. No all-caps except tiny section labels (11 px, letter-spacing 0.06em).

## 4. Spacing, Shape, Elevation
- 4-pt grid: 4, 8, 12, 16, 24, 32.
- Card radius 12 px, button/input radius 8 px, tag chip radius 999 px.
- Cards: 1 px `--border`, shadow `0 1px 2px rgba(15,23,42,.06)`. No heavy shadows.
- Page max width ~1200 px; use `st.columns` with 24 px gaps.

## 5. Components
| Component | Spec |
|-----------|------|
| **Metric card** | Label (muted, 13 px), value (28 px, Inter 700, tabular), optional delta chip. 4 across on the Overview page: *Total records · Clean · Quarantined · Integrity %* |
| **Score badge** | Pill with the numeric R (mono, 2 decimals) and band color background at 12% opacity, text in the full color |
| **Reason tag chip** | Mono 12 px, soft amber background `#FEF3C7`, text `#92400E`; hard-rule tags use soft red `#FEE2E2` / `#991B1B`; one chip per reason |
| **Status badge** | Pending (amber), Overridden (purple), Confirmed (red), Clean (green) |
| **Threshold slider** | Teal track, live count of records that would flip, shown next to it (admin only) |
| **Tables** | Zebra off, row hover `--primary-soft`, sticky header, 40 px row height |
| **Banners** | Error: red-50 bg + red-600 left border + plain-language text. Warning amber. Info blue. |
| **Disclaimer bar** | Persistent slim bar under header: "Research prototype. Not a medical device. Flags require human review." |

## 6. Charts (Plotly)
- Score distribution: histogram of R(x), vertical line at τ, bars colored by band.
- Reason-tag breakdown: horizontal bar chart, sorted descending.
- Detector comparison (Evaluation page): grouped bars (IF / AE / Rules / Ensemble) for Recall and FPR, using the detector colors above.
- Always label axes and units. Start bar axes at 0. Light grid `#E2E8F0`, no chart borders.
- Show the value on hover plus a visible label for the key number.

## 7. Layout Map
```
┌─────────────── Header: logo + "HealthData Poisoning Detector" · role switch ───────────────┐
│ Disclaimer bar                                                                            │
├────────────┬──────────────────────────────────────────────────────────────────────────────┤
│ Sidebar    │ Page title + short description                                              │
│ (navy)     │ [Metric cards x4]                                                           │
│ Upload     │ [Score histogram]            [Reason-tag breakdown]                         │
│ Schema Map │ [Flagged records table → click row → detail drawer: tags, feature contribs, │
│ Scan       │   override (admin)]                                                          │
│ Overview   │                                                                              │
│ Review     │                                                                              │
│ Export     │                                                                              │
│ Evaluation │                                                                              │
│ Audit Log  │                                                                              │
└────────────┴──────────────────────────────────────────────────────────────────────────────┘
```

## 8. Streamlit Theme (`.streamlit/config.toml`)
```toml
[theme]
base = "light"
primaryColor = "#0F766E"
backgroundColor = "#F7FAFC"
secondaryBackgroundColor = "#FFFFFF"
textColor = "#0F172A"
font = "sans serif"

[server]
maxUploadSize = 200
```
Inject Inter and JetBrains Mono through a small CSS block in `app/main.py` (`st.markdown(..., unsafe_allow_html=True)`), loaded once. For strict offline use, bundle the font files in `app/assets/fonts/` rather than loading from a CDN, since the app must make no external requests.

## 9. Tone of UI Copy
- Plain and specific: "12 records quarantined. 9 duplicate, 3 impossible timeline."
- Errors say what happened and what to do next: "This file has no header row. Add column names in the first line and upload again."
- Never alarmist, and never say "malicious" about a record. Say "suspicious" or "needs review".

## 10. Accessibility
- Keyboard-reachable controls, visible focus ring (2 px `--primary`).
- Color is never the only signal (labels and icons accompany risk colors).
- Minimum 15 px body text; tables remain readable at 125% zoom.
