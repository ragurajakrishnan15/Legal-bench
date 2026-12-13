"""Legal task templates.

Each :class:`TaskTemplate` has

* a programmatic ``builder`` that deterministically renders a (prompt, reference) pair from an
  RNG and a difficulty level — used for offline generation and as ground truth seeds;
* ``llm_instructions`` used for few-shot generation when a real LLM provider is configured.

Statutory thresholds and case citations used here are real and stable; party names, contracts,
and fact patterns are fictional.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from src.models import Difficulty, LegalDomain

Builder = Callable[[random.Random, Difficulty], tuple[str, str, dict[str, Any]]]

_N_ITEMS = {Difficulty.EASY: 3, Difficulty.MEDIUM: 5, Difficulty.HARD: 7}

COMPANIES = [
    "Northwind Logistics LLC", "Halcyon Biotech Inc.", "Ardent Robotics Corp.",
    "Bluefin Analytics Ltd.", "Cedar Ridge Health Partners", "Meridian Freight Co.",
    "Quarry Lane Software Inc.", "Solace Energy Holdings", "Tidewater Foods LLC",
    "Vantage Point Media Inc.", "Kestrel Aerospace Corp.", "Lumen Retail Group",
]
STATES = ["Delaware", "New York", "California", "Texas", "Illinois", "Massachusetts"]


def _pair(rng: random.Random) -> tuple[str, str]:
    a, b = rng.sample(COMPANIES, 2)
    return a, b


# ---------------------------------------------------------------------------
# Contract analysis
# ---------------------------------------------------------------------------

CLAUSE_LIBRARY: dict[str, list[str]] = {
    "indemnification": [
        "{a} shall indemnify, defend, and hold harmless {b} from any third-party claims arising "
        "out of {a}'s breach of this Agreement or its gross negligence.",
        "Each party shall indemnify the other against losses arising from its own willful "
        "misconduct or violation of applicable law.",
    ],
    "termination": [
        "Either party may terminate this Agreement upon {days} days' written notice if the other "
        "party materially breaches and fails to cure within that period.",
        "{b} may terminate this Agreement for convenience upon {days} days' prior written notice.",
    ],
    "confidentiality": [
        "Each party shall hold the other's Confidential Information in strict confidence for "
        "{years} years following disclosure and use it solely to perform this Agreement.",
    ],
    "limitation of liability": [
        "Except for indemnification obligations, neither party's aggregate liability shall exceed "
        "the fees paid in the {months} months preceding the claim.",
    ],
    "governing law": [
        "This Agreement shall be governed by the laws of the State of {state}, without regard to "
        "its conflict-of-laws principles.",
    ],
    "assignment": [
        "Neither party may assign this Agreement without the other party's prior written consent, "
        "except to a successor in a merger or sale of substantially all assets.",
    ],
    "force majeure": [
        "Neither party shall be liable for delays caused by events beyond its reasonable control, "
        "including natural disasters, war, or government action.",
    ],
    "payment": [
        "{b} shall pay all undisputed invoices within {days} days of receipt.",
    ],
}


def _fill(text: str, ctx: dict[str, Any]) -> str:
    return text.format(**ctx)


def build_clause_extraction(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, b = _pair(rng)
    ctx = {"a": a, "b": b, "days": rng.choice([15, 30, 45, 60]), "years": rng.choice([2, 3, 5]),
           "months": rng.choice([6, 12, 24]), "state": rng.choice(STATES)}
    kinds = rng.sample(list(CLAUSE_LIBRARY), _N_ITEMS[d] + 1)
    target = rng.choice(kinds)
    lines, target_ref = [], ""
    for i, kind in enumerate(kinds, 1):
        text = _fill(rng.choice(CLAUSE_LIBRARY[kind]), ctx)
        heading = kind.title() if d != Difficulty.HARD else f"Section {i}"
        lines.append(f"{i}.1 {heading}. {text}")
        if kind == target:
            target_ref = f"Clause {i}.1 is the {target} clause: \"{text}\""
    contract = "\n".join(lines)
    prompt = (f"The following is an excerpt from a services agreement between {a} and {b}.\n\n"
              f"{contract}\n\nIdentify and quote the {target} clause, citing its clause number.")
    return prompt, target_ref, {"target_clause": target, "n_clauses": len(kinds)}


RISKY_CLAUSES = [
    ("unlimited liability", "{a}'s liability under this Agreement shall be unlimited, "
     "including for indirect and consequential damages.",
     "it exposes {a} to uncapped liability including consequential damages"),
    ("unilateral amendment", "{b} may amend the terms of this Agreement at any time by posting "
     "revised terms, and continued performance constitutes acceptance.",
     "it lets {b} change the terms without {a}'s signed consent"),
    ("evergreen auto-renewal", "This Agreement renews automatically for successive three-year "
     "terms unless {a} gives notice of non-renewal at least 180 days before expiry.",
     "the long renewal term and 180-day notice window can lock {a} in"),
    ("one-sided termination", "{b} may terminate this Agreement immediately for any reason; "
     "{a} may terminate only for {b}'s uncured material breach.",
     "termination rights are asymmetric and favor {b}"),
    ("broad IP assignment", "All intellectual property conceived by {a} during the term, "
     "whether or not related to the services, shall be owned by {b}.",
     "it assigns {a}'s unrelated IP to {b}"),
]
STANDARD_CLAUSES = [
    "Each party shall comply with all applicable laws in performing this Agreement.",
    "Notices shall be delivered in writing to the addresses set forth above.",
    "This Agreement constitutes the entire agreement between the parties.",
    "Headings are for convenience only and do not affect interpretation.",
    "If any provision is held unenforceable, the remainder shall continue in effect.",
    "The parties are independent contractors and nothing creates a partnership.",
    "This Agreement may be executed in counterparts.",
]


def build_risk_flagging(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, b = _pair(rng)
    n_risky = {Difficulty.EASY: 1, Difficulty.MEDIUM: 1, Difficulty.HARD: 2}[d]
    risky = rng.sample(RISKY_CLAUSES, n_risky)
    standard = rng.sample(STANDARD_CLAUSES, _N_ITEMS[d] - 1)
    items: list[tuple[str, str | None]] = [(s, None) for s in standard]
    items += [(_fill(r[1], {"a": a, "b": b}), r[0]) for r in risky]
    rng.shuffle(items)
    body, flags = [], []
    risk_lookup = {r[0]: r for r in RISKY_CLAUSES}
    for i, (text, kind) in enumerate(items, 1):
        body.append(f"Section {i}. {text}")
        if kind:
            why = _fill(risk_lookup[kind][2], {"a": a, "b": b})
            flags.append(f"Section {i} ({kind}) is a risk for {a} because {why}.")
    prompt = (f"You represent {a}. Review the draft agreement with {b} below and flag every "
              f"clause that poses material risk to your client, explaining why.\n\n"
              + "\n".join(body))
    return prompt, " ".join(flags), {"n_risky": n_risky, "risk_types": [r[0] for r in risky]}


# ---------------------------------------------------------------------------
# Case holding
# ---------------------------------------------------------------------------

HOLDING_SCENARIOS = [
    {
        "facts": "a delivery driver employed by {a} rear-ended a car while detouring two miles to "
                 "pick up personal dry cleaning during a scheduled route",
        "issue": "whether {a} is vicariously liable for the driver's negligence",
        "holding": "{a} is vicariously liable because the detour was a minor deviation that "
                   "remained within the scope of employment",
        "distractor": "The court noted that major departures for purely personal purposes "
                      "(frolics) would fall outside the scope of employment.",
    },
    {
        "facts": "{a} posted an online offer of a $5,000 reward for information leading to the "
                 "recovery of stolen equipment, and a contractor supplied the information without "
                 "knowing of the reward",
        "issue": "whether the contractor may enforce the reward offer",
        "holding": "the contractor may not recover because acceptance of a unilateral offer "
                   "requires knowledge of the offer at the time of performance",
        "distractor": "The court acknowledged that some jurisdictions take a contrary view on "
                      "public-policy grounds.",
    },
    {
        "facts": "police searched the trash bags {a}'s chief officer left at the curb for "
                 "municipal collection without a warrant",
        "issue": "whether the warrantless search violated the Fourth Amendment",
        "holding": "the search did not violate the Fourth Amendment because there is no "
                   "reasonable expectation of privacy in garbage left for collection in an area "
                   "accessible to the public",
        "distractor": "The court declined to decide whether the result would differ for trash "
                      "kept within the curtilage of the home.",
    },
    {
        "facts": "{a} signed a non-compete barring a departing engineer from working for any "
                 "technology company worldwide for five years",
        "issue": "whether the non-compete is enforceable",
        "holding": "the covenant is unenforceable because its worldwide scope and five-year "
                   "duration are broader than necessary to protect a legitimate business interest",
        "distractor": "The court observed that a narrower covenant limited to direct competitors "
                      "for one year might have been upheld.",
    },
]


def build_holding_identification(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, _ = _pair(rng)
    sc = rng.choice(HOLDING_SCENARIOS)
    ctx = {"a": a}
    facts, issue, holding = (_fill(sc[k], ctx) for k in ("facts", "issue", "holding"))
    parts = [f"In this case, {facts}. The question presented was {issue}."]
    if d != Difficulty.EASY:
        parts.append(sc["distractor"])
    if d == Difficulty.HARD:
        parts.append("The dissent argued that the majority's rule would be difficult to "
                     "administer, but did not dispute the governing standard.")
    parts.append(f"We hold that {holding}.")
    if d == Difficulty.HARD:
        rng.shuffle(parts)
    prompt = ("Read the following opinion excerpt and state the court's holding in one or two "
              "sentences, distinguishing it from dicta.\n\n" + " ".join(parts))
    reference = f"The holding is that {holding}."
    if d != Difficulty.EASY:
        reference += " The remark about other situations is dicta, not part of the holding."
    return prompt, reference, {"issue": issue}


PRECEDENTS = [
    ("Miranda v. Arizona, 384 U.S. 436 (1966)",
     "a suspect in custody was interrogated without being told of the right to remain silent",
     "statements from custodial interrogation are inadmissible absent warnings of the right to "
     "silence and to counsel"),
    ("Gideon v. Wainwright, 372 U.S. 335 (1963)",
     "an indigent felony defendant asked for a lawyer and the state court refused to appoint one",
     "the Sixth Amendment requires states to appoint counsel for indigent felony defendants"),
    ("Bell Atlantic Corp. v. Twombly, 550 U.S. 544 (2007)",
     "an antitrust complaint alleged only parallel conduct without facts suggesting agreement",
     "a complaint must plead enough facts to state a claim that is plausible on its face"),
    ("Celotex Corp. v. Catrett, 477 U.S. 317 (1986)",
     "a defendant moved for summary judgment by pointing out that the plaintiff had no evidence "
     "on an element the plaintiff must prove at trial",
     "the movant need not negate the opponent's claim; it may point to an absence of evidence"),
    ("Palsgraf v. Long Island R.R. Co., 248 N.Y. 339 (1928)",
     "a bystander far down a platform was injured by an unforeseeable chain of events set off by "
     "railroad employees helping a passenger",
     "a duty of care is owed only to plaintiffs within the foreseeable zone of danger"),
    ("Hadley v. Baxendale, 9 Ex. 341 (1854)",
     "a carrier's delay caused a mill to lose profits the carrier had no reason to anticipate",
     "consequential damages are recoverable only if they were reasonably foreseeable at the time "
     "of contracting"),
    ("Brown v. Board of Education, 347 U.S. 483 (1954)",
     "a state assigned children to public schools solely on the basis of race",
     "state-mandated racial segregation in public schools violates the Equal Protection Clause"),
]


def build_precedent_matching(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    options = rng.sample(PRECEDENTS, {Difficulty.EASY: 3, Difficulty.MEDIUM: 4,
                                      Difficulty.HARD: 5}[d])
    correct = rng.choice(options)
    a, _ = _pair(rng)
    facts = correct[1].replace("a defendant", f"{a}") if "defendant moved" in correct[1] else \
        correct[1]
    letters = "ABCDE"
    listing = "\n".join(f"({letters[i]}) {o[0]}" for i, o in enumerate(options))
    prompt = (f"Facts: {facts[0].upper() + facts[1:]}.\n\nWhich of the following precedents most "
              f"directly controls? Explain the governing rule.\n\n{listing}")
    letter = letters[options.index(correct)]
    reference = (f"({letter}) {correct[0]} controls, because it holds that {correct[2]}.")
    return prompt, reference, {"answer": letter, "case": correct[0]}


# ---------------------------------------------------------------------------
# Statutory interpretation
# ---------------------------------------------------------------------------

EMPLOYMENT_STATUTES = [
    ("Title VII of the Civil Rights Act of 1964", "42 U.S.C. § 2000e(b)", 15,
     "employees for each working day in each of twenty or more calendar weeks"),
    ("the Age Discrimination in Employment Act", "29 U.S.C. § 630(b)", 20,
     "employees for each working day in each of twenty or more calendar weeks"),
    ("Title I of the Americans with Disabilities Act", "42 U.S.C. § 12111(5)", 15,
     "employees for each working day in each of twenty or more calendar weeks"),
    ("the Family and Medical Leave Act", "29 U.S.C. § 2611(4)", 50,
     "employees for each working day during each of 20 or more calendar workweeks"),
]


def build_statute_application(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, _ = _pair(rng)
    name, cite, threshold, rule = rng.choice(EMPLOYMENT_STATUTES)
    if d == Difficulty.EASY:
        n = threshold + rng.choice([-8, -5, 10, 25])
        weeks = 30
    else:
        n = threshold + rng.choice([-1, 0, 1, 2])
        weeks = rng.choice([18, 19, 20, 22]) if d == Difficulty.HARD else 30
    covered = n >= threshold and weeks >= 20
    prompt = (f"{a} employed {n} employees on each working day for {weeks} calendar weeks in the "
              f"current year. Is {a} a covered employer under {name}? Apply the statutory "
              f"definition and cite it.")
    reason = (f"Under {cite}, an employer is covered if it has {threshold} or more {rule}. "
              f"{a} had {n} employees for {weeks} weeks")
    if covered:
        reference = f"Yes. {reason}, which meets both the headcount and duration requirements."
    else:
        failed = "headcount" if n < threshold else "twenty-week duration"
        reference = f"No. {reason}, which fails the {failed} requirement."
    return prompt, reference, {"covered": covered, "threshold": threshold}


SOF_SCENARIOS = [
    ("specially manufactured goods",
     "{b} orally ordered $40,000 of custom-engraved machine housings from {a}; {a} completed half "
     "of the housings before {b} repudiated",
     "Yes. Although the contract is for goods of $500 or more and is not in writing, the "
     "specially-manufactured-goods exception in UCC § 2-201(3)(a) applies because the goods are "
     "not suitable for sale to others and {a} made a substantial beginning before repudiation."),
    ("merchant confirmation",
     "{a} and {b}, both merchants, orally agreed to a $25,000 sale of steel; {a} sent a signed "
     "confirmation the next day and {b} did not object within ten days",
     "Yes. Under the merchant-confirmation exception in UCC § 2-201(2), a written confirmation "
     "sent within a reasonable time binds the recipient merchant who has reason to know its "
     "contents and fails to object in writing within ten days."),
    ("partial performance",
     "{b} orally agreed to buy 1,000 widgets for $12,000; {a} delivered 400 widgets, which {b} "
     "accepted, before {b} refused the remainder",
     "Partly. Under UCC § 2-201(3)(c), the contract is enforceable only for the 400 widgets that "
     "were received and accepted; the remaining 600 are unenforceable absent a writing."),
    ("no exception",
     "{b} orally agreed to buy $18,000 of standard office furniture from {a}'s catalog; nothing "
     "was delivered or paid before {b} backed out",
     "No. The contract is for goods of $500 or more under UCC § 2-201(1), there is no signed "
     "writing, and no exception applies because the goods are standard catalog items and there "
     "was no payment, acceptance, confirmation, or admission."),
]


def build_exception_handling(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, b = _pair(rng)
    pool = SOF_SCENARIOS if d != Difficulty.EASY else [SOF_SCENARIOS[0], SOF_SCENARIOS[3]]
    kind, facts, ref = rng.choice(pool)
    ctx = {"a": a, "b": b}
    prompt = (f"{_fill(facts, ctx)}. {a} sues for breach and {b} raises the statute of frauds. "
              f"Is the contract enforceable? Identify the governing rule and any applicable "
              f"exception.")
    return prompt, _fill(ref, ctx), {"exception": kind}


# ---------------------------------------------------------------------------
# Citation verification
# ---------------------------------------------------------------------------

REAL_CITES = [
    ("Marbury v. Madison", 5, "U.S.", 137, 1803),
    ("Miranda v. Arizona", 384, "U.S.", 436, 1966),
    ("Gideon v. Wainwright", 372, "U.S.", 335, 1963),
    ("Brown v. Board of Education", 347, "U.S.", 483, 1954),
    ("Celotex Corp. v. Catrett", 477, "U.S.", 317, 1986),
    ("Bell Atlantic Corp. v. Twombly", 550, "U.S.", 544, 2007),
    ("Ashcroft v. Iqbal", 556, "U.S.", 662, 2009),
    ("Loper Bright Enterprises v. Raimondo", 603, "U.S.", 369, 2024),
    ("Anderson v. Liberty Lobby, Inc.", 477, "U.S.", 242, 1986),
    ("International Shoe Co. v. Washington", 326, "U.S.", 310, 1945),
]
FAKE_CASE_NAMES = [
    "Harmon v. Delacroix Shipping Co.", "Whitfield v. Pellham Industries",
    "Ostrander v. Grayline Mutual", "Castellan v. Brightwater Holdings",
    "Penrose v. Atlas Fidelity Corp.",
]


def _fmt(c: tuple) -> str:
    return f"{c[0]}, {c[1]} {c[2]} {c[3]} ({c[4]})"


def build_citation_accuracy(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    case = rng.choice(REAL_CITES)
    correct = rng.random() < 0.4
    shown = list(case)
    error = None
    if not correct:
        error = rng.choice(["volume", "page", "year"] if d != Difficulty.EASY else ["year"])
        idx = {"volume": 1, "page": 3, "year": 4}[error]
        shown[idx] = case[idx] + rng.choice([-11, -3, 2, 9, 14])
    prompt = (f"Verify the following citation. State whether it is accurate and, if not, give "
              f"the correct citation in Bluebook form.\n\n{_fmt(tuple(shown))}")
    if correct:
        reference = f"The citation is accurate: {_fmt(case)}."
    else:
        reference = (f"The citation is inaccurate: the {error} is wrong. The correct citation is "
                     f"{_fmt(case)}.")
    return prompt, reference, {"accurate": correct, "error_field": error}


def build_hallucination_detection(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    n_real = {Difficulty.EASY: 1, Difficulty.MEDIUM: 2, Difficulty.HARD: 3}[d]
    reals = rng.sample(REAL_CITES, n_real)
    fake = (rng.choice(FAKE_CASE_NAMES), rng.randint(400, 590), "U.S.", rng.randint(100, 990),
            rng.randint(1970, 2015))
    cites = [*reals, fake]
    rng.shuffle(cites)
    memo = " ".join(f"See {_fmt(c)}." for c in cites)
    prompt = ("A draft brief contains the following authorities. Identify any citation that "
              "appears to be fabricated (non-existent case) and explain how you determined it.\n\n"
              + memo)
    reference = (f"{_fmt(fake)} appears to be fabricated: no such case is reported at that "
                 f"volume and page. The remaining authorities ("
                 + "; ".join(_fmt(c) for c in reals) + ") are genuine.")
    return prompt, reference, {"fabricated": fake[0], "n_real": n_real}


# ---------------------------------------------------------------------------
# Due diligence
# ---------------------------------------------------------------------------

DD_CHECKLIST = [
    "certificate of incorporation", "bylaws", "capitalization table", "board minutes",
    "material customer contracts", "IP assignment agreements", "litigation summary",
    "federal tax returns (3 years)", "employee offer letters", "insurance policies",
]


def build_checklist_completion(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, _ = _pair(rng)
    n_missing = {Difficulty.EASY: 1, Difficulty.MEDIUM: 2, Difficulty.HARD: 3}[d]
    missing = rng.sample(DD_CHECKLIST, n_missing)
    present = [x for x in DD_CHECKLIST if x not in missing]
    rng.shuffle(present)
    folders = [f"{i:02d}_{x.replace(' ', '_')}" for i, x in enumerate(present, 1)]
    prompt = (f"You are conducting acquisition due diligence on {a}. The standard checklist "
              f"requires: {', '.join(DD_CHECKLIST)}.\n\nThe data room contains these folders:\n"
              + "\n".join(folders) + "\n\nList every checklist item that is missing from the "
              "data room.")
    reference = ("The data room is missing: " + ", ".join(sorted(missing)) + ". All other "
                 "checklist items are present.")
    return prompt, reference, {"missing": sorted(missing)}


DD_FACTS = [
    ("change-of-control", "Its largest customer contract (38% of revenue) allows the customer to "
     "terminate upon a change of control.", True),
    ("pending litigation", "A former distributor has filed a $4.2 million breach-of-contract suit "
     "that is in discovery.", True),
    ("expired license", "Its state money-transmitter license expired four months ago and no "
     "renewal has been filed.", True),
    ("unassigned IP", "Two founding engineers never signed invention assignment agreements.", True),
    ("routine lease", "It leases office space under a standard five-year lease with two years "
     "remaining.", False),
    ("clean audit", "Its financial statements received an unqualified audit opinion last year.",
     False),
    ("standard benefits", "It offers a 401(k) plan with a 3% employer match.", False),
]


def build_risk_flag_extraction(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, _ = _pair(rng)
    n = _N_ITEMS[d]
    risky = [f for f in DD_FACTS if f[2]]
    benign = [f for f in DD_FACTS if not f[2]]
    k = min(len(risky), max(1, n // 2))
    chosen = rng.sample(risky, k) + rng.sample(benign, min(len(benign), n - k))
    rng.shuffle(chosen)
    prompt = (f"Summarize the material risk flags from the following diligence notes on {a}, "
              f"ignoring routine items.\n\n" + "\n".join(f"- {f[1]}" for f in chosen))
    flags = [f for f in chosen if f[2]]
    reference = "Risk flags: " + " ".join(f"({f[0]}) {f[1]}" for f in flags) + \
        " The remaining items are routine."
    return prompt, reference, {"flags": [f[0] for f in flags]}


# ---------------------------------------------------------------------------
# Regulatory compliance
# ---------------------------------------------------------------------------

BREACH_RULES = [
    ("GDPR", "an EU-resident customer database containing names and email addresses",
     "notify the competent supervisory authority without undue delay and, where feasible, within "
     "72 hours of becoming aware of the breach under GDPR Article 33(1)"),
    ("HIPAA", "unsecured protected health information of 300 patients",
     "notify affected individuals without unreasonable delay and no later than 60 calendar days "
     "after discovery under 45 C.F.R. § 164.404, and log the breach for annual reporting to HHS "
     "because fewer than 500 individuals were affected"),
    ("SEC Form 8-K Item 1.05", "core operational systems of a U.S. public company, which the "
     "company has determined is a material cybersecurity incident",
     "file a Form 8-K under Item 1.05 within four business days after determining the incident is "
     "material"),
    ("NYDFS Part 500", "systems of a New York-licensed insurer, in an event that must be reported "
     "to another government body",
     "notify the superintendent within 72 hours of determining that a cybersecurity incident has "
     "occurred under 23 NYCRR § 500.17(a)"),
]


def build_compliance_mapping(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, _ = _pair(rng)
    regime, data, obligation = rng.choice(BREACH_RULES)
    extra = ""
    if d == Difficulty.HARD:
        extra = (" The general counsel suggests waiting until the forensic investigation is "
                 "complete before taking any action.")
    prompt = (f"{a} discovered unauthorized access to {data}.{extra} Under {regime}, what "
              f"notification obligation applies and what is the deadline?")
    reference = f"{a} must {obligation}."
    if extra:
        reference += " Waiting for the investigation to finish does not extend the deadline."
    return prompt, reference, {"regime": regime}


GDPR_ART13 = [
    "identity and contact details of the controller", "contact details of the DPO",
    "purposes and legal basis of processing", "recipients of personal data",
    "international transfers", "retention period", "data subject rights",
    "right to lodge a complaint with a supervisory authority",
]


def build_regulatory_gap_analysis(rng: random.Random, d: Difficulty) -> tuple[str, str, dict]:
    a, _ = _pair(rng)
    n_missing = {Difficulty.EASY: 1, Difficulty.MEDIUM: 2, Difficulty.HARD: 3}[d]
    missing = rng.sample(GDPR_ART13, n_missing)
    covered = [x for x in GDPR_ART13 if x not in missing]
    rng.shuffle(covered)
    prompt = (f"{a}'s privacy notice for EU users discloses the following: "
              + "; ".join(covered) + ". Under GDPR Article 13, identify which required "
              "disclosures are missing.")
    reference = ("Under GDPR Article 13, the notice is missing: " + "; ".join(sorted(missing))
                 + ".")
    return prompt, reference, {"missing": sorted(missing)}


def _tidy(text: str) -> str:
    """Collapse the double period produced when a name like 'Corp.' ends a sentence."""
    return re.sub(r"(?<!\.)\.\.(?!\.)", ".", text)


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


@dataclass
class TaskTemplate:
    task_name: str
    domain: LegalDomain
    description: str
    builder: Builder
    difficulties: tuple[Difficulty, ...] = (Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD)
    version: str = "v1"
    llm_instructions: str = ""
    seed_examples: list[dict[str, str]] = field(default_factory=list)

    @property
    def template_id(self) -> str:
        return f"{self.task_name}_{self.version}"

    def render(self, rng: random.Random, difficulty: Difficulty) -> tuple[str, str, dict]:
        prompt, reference, meta = self.builder(rng, difficulty)
        return _tidy(prompt), _tidy(reference), meta

    def make_seeds(self, n: int = 3, seed: int = 0) -> list[dict[str, str]]:
        """Deterministic seed examples for few-shot LLM generation."""
        if self.seed_examples:
            return self.seed_examples[:n]
        rng = random.Random(f"{self.task_name}:{seed}")
        out = []
        for i in range(n):
            diff = self.difficulties[i % len(self.difficulties)]
            p, r, _ = self.render(rng, diff)
            out.append({"difficulty": diff.value, "prompt": p, "reference_answer": r})
        return out


def _t(name: str, domain: LegalDomain, desc: str, builder: Builder, **kw: Any) -> TaskTemplate:
    return TaskTemplate(task_name=name, domain=domain, description=desc, builder=builder,
                        llm_instructions=kw.pop("llm_instructions", desc), **kw)


_E, _M, _H = Difficulty.EASY, Difficulty.MEDIUM, Difficulty.HARD
_LD = LegalDomain

TASK_TEMPLATES: dict[str, TaskTemplate] = {
    t.task_name: t
    for t in [
        _t("clause_extraction", _LD.CONTRACT_ANALYSIS,
           "Locate and quote a named clause in a contract excerpt.", build_clause_extraction),
        _t("risk_flagging", _LD.CONTRACT_ANALYSIS,
           "Flag contract clauses that create material risk for the represented party.",
           build_risk_flagging),
        _t("holding_identification", _LD.CASE_HOLDING,
           "State a court's holding from an opinion excerpt, separating holding from dicta.",
           build_holding_identification, difficulties=(_M, _H)),
        _t("precedent_matching", _LD.CASE_HOLDING,
           "Choose the controlling precedent for a fact pattern and state its rule.",
           build_precedent_matching, difficulties=(_M, _H)),
        _t("statute_application", _LD.STATUTORY_INTERPRETATION,
           "Apply a statutory employer-coverage threshold to facts.", build_statute_application,
           difficulties=(_M, _H)),
        _t("exception_handling", _LD.STATUTORY_INTERPRETATION,
           "Apply the UCC statute of frauds and its exceptions.", build_exception_handling,
           difficulties=(_M, _H)),
        _t("citation_accuracy", _LD.CITATION_VERIFICATION,
           "Verify a case citation and correct it in Bluebook form.", build_citation_accuracy,
           difficulties=(_H,)),
        _t("hallucination_detection", _LD.CITATION_VERIFICATION,
           "Identify fabricated authorities in a list of citations.",
           build_hallucination_detection, difficulties=(_H,)),
        _t("checklist_completion", _LD.DUE_DILIGENCE,
           "Find missing due-diligence checklist items in a data room index.",
           build_checklist_completion, difficulties=(_E, _M)),
        _t("risk_flag_extraction", _LD.DUE_DILIGENCE,
           "Extract material risk flags from diligence notes.", build_risk_flag_extraction,
           difficulties=(_E, _M)),
        _t("compliance_mapping", _LD.REGULATORY_COMPLIANCE,
           "Map an incident to its regulatory notification obligation and deadline.",
           build_compliance_mapping, difficulties=(_M, _H)),
        _t("regulatory_gap_analysis", _LD.REGULATORY_COMPLIANCE,
           "Identify missing GDPR Article 13 disclosures in a privacy notice.",
           build_regulatory_gap_analysis, difficulties=(_M, _H)),
    ]
}


def tasks_for(domains: list[str] | None = None, tasks: list[str] | None = None
              ) -> list[TaskTemplate]:
    """Select templates by domain and/or task name (``None`` or ``['all']`` = everything)."""
    selected = list(TASK_TEMPLATES.values())
    if domains and "all" not in domains:
        wanted = {LegalDomain(d) for d in domains}
        selected = [t for t in selected if t.domain in wanted]
    if tasks and "all" not in tasks:
        unknown = set(tasks) - set(TASK_TEMPLATES)
        if unknown:
            raise ValueError(f"Unknown task(s): {sorted(unknown)}")
        selected = [t for t in selected if t.task_name in tasks]
    return selected
