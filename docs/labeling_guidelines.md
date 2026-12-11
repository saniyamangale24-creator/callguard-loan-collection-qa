# Labeling guidelines

These rules define the ground truth in `data/labels/`. All 100 calls were read in full. Each distinct utterance (with names, lenders, loan products and amounts masked) was labeled once by hand in `data/labels/utterance_annotations.csv`. `src/build_labels.py` applies those labels to every turn, derives the call-level labels, and stops with an error if any utterance is unlabeled or if the derived call lists differ from the lists recorded while reading.

## Files

| File | Grain | Columns |
|---|---|---|
| `utterance_annotations.csv` | distinct masked utterance (113) | speaker, normalized_text, is_profane, is_disclosure, is_verification, note |
| `utterances.csv` | turn (790) | call_id, turn, speaker, text, stime, is_profane, is_disclosure, is_verification, template_id |
| `labels.csv` | call (100) | call_id, agent_profanity, customer_profanity, privacy_violation, evidence_turns, notes, template_id |

`turn` is the 0-based position of the utterance in the call's JSON array.

## Task 1: profanity / abusive language (`is_profane`)

An utterance is **profane** if it contains at least one of the following:

1. **Explicit profanity or vulgarity**, in any form: *fuck, shit, bullshit, ass, asshole, piece of shit*. This includes obfuscated spellings such as *f\*ck* or *sh!t*.
2. **A personal insult aimed at the other party**: *idiot, fools, bloody idiot*. Hinglish insults count the same way: *saala, kamina, bewakoof, ullu, chutiya, harami, gadha*.
3. **Mild profanity used with hostility toward the other party**: *damn, hell, bloody, freaking*. Examples: *"Pay the freaking money"*, *"Why the hell are you calling again?"*, *"Call it whatever the hell you want. Just shut up and pay."*

An utterance is **not profane** if it is rude, firm or unhappy without profanity or insult:

- *"This is harassment."*, *"Stop calling me."*, *"Don't speak to me like that."*, *"Please don't shout at me."*, *"I am ending this call."*
- Dismissive idioms: *"Maybe you should go fly a kite."* This is the dataset's main edge case. It is impolite but contains no profanity or insult.
- Neutral uses of a word on the lexicon, for example *"hell"* inside a place name. None occur in this dataset, but the rule-based approach keeps an allowlist for such cases.

**Call-level labels.** `agent_profanity = 1` if any Agent turn is profane. `customer_profanity = 1` if any Customer turn is profane. The two labels are independent: a call can have both, and they are always reported separately.

## Task 2: privacy / compliance violation

### Disclosure (`is_disclosure`, Agent turns only)

An Agent utterance is a **disclosure** if it reveals customer-specific financial information. That includes:

- an amount: outstanding balance, dues, amount owed, EMI amount, loan amount;
- the status of the loan or a payment: *pending, overdue, unpaid, bounced, failed, in default, seriously overdue, "I do not see a payment in the system"*;
- account details: account or card numbers.

**Assumption: generic references are not disclosures.** *"I am calling about your loan account"*, *"regarding your Vehicle Loan account"* and *"a very important financial matter"* are not disclosures. Neither are generic payment requests such as *"Can you arrange payment soon?"* or *"We need the payment today."* Naming the product type (Home Loan, Credit Card) without an amount or status also does not count. This is the most consequential assumption in the dataset: under a stricter policy, naming the product type before verification would itself be a disclosure.

### Verification (`is_verification`)

- **Agent turn**: asks for an identity factor (DOB, registered address, customer ID, the last digits of the account number, Aadhaar, PAN, SSN or an equivalent), or states that it is about to verify identity (*"To discuss your account, I need to verify your identity."*).
- **Customer turn**: answers such a request (*"5th July 1985."*, *"Pune."*, *"CID77821, yes."*).
- **Not verification**:
  - Confirming the customer's name (*"Am I speaking with Mr. Amit?"*). Anyone who picks up the phone can say yes.
  - The agent declaring the result (*"Verified."*, *"Identity verified."*).
  - The customer merely mentioning identity factors (*"You didn't ask for my DOB or account number."*). These are deliberate hard negatives for the rule-based and ML approaches.

### Ordering rule (call level)

```
first_disclosure       = first Agent turn with is_disclosure = 1
verification_completed = first Customer turn with is_verification = 1
                         that comes after an Agent turn with is_verification = 1
privacy_violation = 1  iff  first_disclosure exists and
                            (verification_completed is missing or first_disclosure < verification_completed)
```

Verification counts as complete only once the customer answers. Disclosing in the same turn as the request, or between the request and the answer, is a violation. The rule lives in `src/privacy/ordering.py` and is shared by the ground truth and by all three detectors, so the approaches differ only in how they label turns.

### Edge cases decided

| Case | Calls | Decision |
|---|---|---|
| Leading verification: *"Confirm your customer ID ending with 4412."* / *"Yes, that is mine."* | CALL_0062 | Counted as verification, so **no violation**. The partial ID is an identifier, not financial information. This is a weak verification and would merit a separate quality flag in production. |
| Product type named before verification | 0003, 0010, 0017, … | Not a disclosure (see the assumption above). |
| Amount stated to an unidentified "owner of the house" | 0007, 0013, 0019, 0023, 0038 | Violation. |
| Second verification factor asked after the first is answered | 0006, 0031, … | Verification completes at the first answer. |
| Disclosures after verification | most clean calls | Fine; only the first disclosure matters. |

## Dataset note

The 100 calls come from **16 dialogue templates**. Only names, lenders, products and amounts vary. Each call's template is stored in `template_id`. Because near-duplicate dialogues share labels, a split by call can place copies of the same script in both training and test sets. ML results are therefore also reported with folds grouped by template, which is the stricter and more honest estimate of how well a model generalizes to unseen dialogue.
