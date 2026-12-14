"""The site's own text is translated ahead of time; the languages are the 14 picked for its readers.

Revision ID: k8t3r4n5s6l7
Revises: t6b7c8d9e0f1
Create Date: 2026-12-10 18:00:00.000000

10 December, Justin, on the language audit (43 languages, exactly PLaMo's list; a 547 MB download before the first
word changes): "Yes, build it", to: translate the site's own text here and ship it a file a language, keep PLaMo as
an optional fallback for what the files do not hold, leave the Book in English, and offer about 12 languages picked
for the site's readers rather than the model's card.

- `public.languages`: the 14 and English. Kept: Arabic, Chinese (Simplified, was "Chinese"), French, German, Hindi,
  Italian, Japanese, Nepali, Punjabi, Spanish, Tagalog, Vietnamese. Added: Greek and Chinese (Traditional, for
  Cantonese readers), neither of which PLaMo names. The other 30 are dropped, kept below for the downgrade. Their
  signed names stay on record in docs/research/plamo-localised-names.md.
- The code check admits a script subtag (`zh-hant`).
- A site language left on a dropped language comes home to English first.
- S5 policy `language` says the new order.

Greek's site name is proposed here, not signed (S5 proposal); Traditional Chinese takes the signed Chinese name,
which is written the same in both scripts.
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "k8t3r4n5s6l7"
down_revision: str | Sequence[str] | None = "t6b7c8d9e0f1"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

KEPT = ("en", "ar", "zh", "fr", "de", "hi", "it", "ja", "ne", "pa", "es", "tl", "vi")

ADDED = (
    # code, name, native name, rtl, site name
    ("el", "Greek", "Ελληνικά", False, "Τίποτα στο μανίκι"),
    ("zh-hant", "Chinese (Traditional)", "繁體中文", False, "光明正大"),
)

DROPPED = (
    ("eu", "Basque", "Euskara", False, "Mahukan ez dago ezer"),
    ("bn", "Bengali", "বাংলা", False, "হাতার ভেতরে কিছু নেই"),
    ("bg", "Bulgarian", "Български", False, "Нищо в ръкава"),
    ("my", "Burmese", "မြန်မာ", False, "ဘာမှ ဖုံးကွယ်ထားတာ မရှိ"),
    ("ca", "Catalan", "Català", False, "Res a les mànigues"),
    ("hr", "Croatian", "Hrvatski", False, "Ništa u rukavu"),
    ("nl", "Dutch", "Nederlands", False, "Niets in de mouw"),
    ("et", "Estonian", "Eesti", False, "Varrukas pole midagi"),
    ("gu", "Gujarati", "ગુજરાતી", False, "આસ્તીનમાં કંઈ નથી"),
    ("he", "Hebrew", "עברית", True, "אין שום דבר בשרוול"),
    ("hu", "Hungarian", "Magyar", False, "Nincs semmi az ujjamban"),
    ("id", "Indonesian", "Bahasa Indonesia", False, "Tanpa udang di balik batu"),
    ("jv", "Javanese", "Basa Jawa", False, "Ora ana sing didhelikake"),
    ("km", "Khmer", "ខ្មែរ", False, "គ្មានល្បិចកល"),
    ("ko", "Korean", "한국어", False, "속임수 없습니다"),
    ("lv", "Latvian", "Latviešu", False, "Nekā piedurknē"),
    ("lt", "Lithuanian", "Lietuvių", False, "Nieko rankovėje"),
    ("ms", "Malay", "Bahasa Melayu", False, "Tiada udang di sebalik batu"),
    ("mr", "Marathi", "मराठी", False, "बाहीत काही नाही"),
    ("fa", "Persian", "فارسی", True, "چیزی در آستین نیست"),
    ("pl", "Polish", "Polski", False, "Nic w rękawie"),
    ("ru", "Russian", "Русский", False, "В рукаве пусто"),
    ("sr", "Serbian", "Српски", False, "Ништа у рукаву"),
    ("sk", "Slovak", "Slovenčina", False, "Nič v rukáve"),
    ("sl", "Slovenian", "Slovenščina", False, "Nič v rokavu"),
    ("sw", "Swahili", "Kiswahili", False, "Hakuna hila"),
    ("ta", "Tamil", "தமிழ்", False, "மறைப்பதற்கு எதுவும் இல்லை"),
    ("te", "Telugu", "తెలుగు", False, "దాచడానికి ఏమీ లేదు"),
    ("th", "Thai", "ไทย", False, "ไม่มีเล่ห์เหลี่ยม"),
    ("ur", "Urdu", "اردو", True, "آستین میں کچھ نہیں"),
)

POLICY_WAS = (
    "The site speaks the language Justin chose in the chat terminal's settings (public.site_language), and the "
    "Liberty Machine reads that choice on every page. The translator is PLaMo 3 Translate 0.8B (Preferred "
    "Networks), run in the visitor's browser (frontend lib/browserTranslator.ts): only the 43 languages it "
    "names are offered (public.languages), and a translation is a view of the English made on the way to the "
    "screen and kept in the browser, never written back. English is the source and the record: "
    "DECISIONS.md, the policies and the ledger stay English. The site's own name is localised: each "
    "language's signed name for Nothing Up is its record (public.languages.site_name, signed 17 "
    "November in docs/research/plamo-localised-names.md), and the browser translator asks PLaMo for it as a glossary pair, "
    "the English in and the signed name out. The other names (Thorp, Demiton, the Orbitals) are left as they "
    "are."
)
POLICY_NOW = (
    "The site speaks the language Justin chose in the chat terminal's settings (public.site_language), or the one a "
    "visitor picks in their own browser, and the Liberty Machine reads that choice on every page. The site's own "
    "text is translated ahead of time and shipped a file a language (frontend public/i18n/<code>.json, made from the "
    "build by scripts/i18n-extract.ts); the 14 languages picked for the site's readers are offered "
    "(public.languages), each with its file. What a file does not hold (text drawn after the page loads, new text "
    "since the last run) stays in English unless the reader asks PLaMo 3 Translate 0.8B, run in their browser, to "
    "translate it. The Book stays in English. A translation is a view of the English, never written back, and "
    "never a training text: English is the source and the record, and DECISIONS.md, the policies and the ledger "
    "stay English. The site's own name is localised: each language's signed name for Nothing Up is its record "
    "(public.languages.site_name). The other names (Thorp, Demiton, the Orbitals) are left as they are."
)

ADOPTED_WAS = '2026-11-17, Justin: "i approve all of them"'
ADOPTED_NOW = '2026-12-10, Justin: "Yes, build it"'

CODE_CHECK_WAS = "code ~ '^[a-z]{2,3}$'"
CODE_CHECK_NOW = "code ~ '^[a-z]{2,3}(-[a-z]{4})?$'"


def _insert(rows) -> None:
    bind = op.get_bind()
    for code, name, native, rtl, site in rows:
        bind.execute(
            sa.text(
                "insert into public.languages (code, name, native_name, rtl, is_source, site_name)"
                " values (:c, :n, :nn, :r, false, :s) on conflict (code) do nothing"
            ),
            {"c": code, "n": name, "nn": native, "r": rtl, "s": site},
        )


def _policy(was: str, now: str, adopted: str) -> None:
    op.get_bind().execute(
        sa.text(
            "update metasystem.s5_policies set statement = :now, adopted = :adopted"
            " where key = 'language' and statement = :was"
        ),
        {"now": now, "was": was, "adopted": adopted},
    )


def upgrade() -> None:
    op.execute("alter table public.languages drop constraint if exists languages_code_check")
    op.execute(f"alter table public.languages add constraint languages_code_check check ({CODE_CHECK_NOW})")
    _insert(ADDED)
    op.execute("update public.languages set name = 'Chinese (Simplified)', native_name = '简体中文' where code = 'zh'")
    keep = ", ".join(f"'{c}'" for c in (*KEPT, *(r[0] for r in ADDED)))
    op.execute(f"update public.site_language set code = 'en' where code not in ({keep})")
    op.execute(f"delete from public.languages where code not in ({keep})")
    _policy(POLICY_WAS, POLICY_NOW, ADOPTED_NOW)


def downgrade() -> None:
    _policy(POLICY_NOW, POLICY_WAS, ADOPTED_WAS)
    _insert(DROPPED)
    op.execute("update public.languages set name = 'Chinese', native_name = '中文' where code = 'zh'")
    added = ", ".join(f"'{r[0]}'" for r in ADDED)
    op.execute(f"update public.site_language set code = 'en' where code in ({added})")
    op.execute(f"delete from public.languages where code in ({added})")
    op.execute("alter table public.languages drop constraint if exists languages_code_check")
    op.execute(f"alter table public.languages add constraint languages_code_check check ({CODE_CHECK_WAS})")
