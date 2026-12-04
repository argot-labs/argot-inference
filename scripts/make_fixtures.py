#!/usr/bin/env python3
"""Write tests/fixtures/golden.json from the fp32 reference model.

Development tool only: it produces the answers `argot-inference verify` checks against. The engine
never needs Python. Run it again only when the published model changes.

    pip install torch sentence-transformers
    python scripts/make_fixtures.py [--model argot-labs/artha-embed-indianfs-v1]

Every text here is made up. Do not add text taken from a training or evaluation corpus.
"""

import argparse
import json
from pathlib import Path

from sentence_transformers import SentenceTransformer

QUERIES = [
    "How do I change the mobile number linked to my account?",
    "late payment charges on credit card",
    "What is the minimum balance for a savings account?",
    "Can I close a fixed deposit early?",
    "annual fee waiver",
    "I did not make this card transaction, how do I dispute it?",
    "documents needed for a home loan",
    "reset netbanking pasword",
    "UPI limit per day",
    "क्रेडिट कार्ड का वार्षिक शुल्क क्या है?",
    "block lost debit card",
    "What happens to my insurance cover if I miss a premium?",
]

DOCUMENTS = [
    "To update your registered mobile number, sign in, open Profile, choose Contact details and "
    "confirm the change with the one-time password sent to your email address.",
    "A late payment fee applies when the minimum amount due is not received by the payment due date.",
    "Premature closure of a term deposit is allowed. The interest rate paid is the rate for the "
    "period the money stayed with the bank, less a penalty.",
    "The annual fee is reversed when yearly spends cross the threshold shown in your card's terms.",
    "Raise a dispute from the card statement within thirty days. Block the card first if you think "
    "it has been misused.",
    "Salaried applicants provide proof of identity, proof of address, recent salary slips and six "
    "months of bank statements. Self-employed applicants provide tax returns instead.",
    "A policy lapses if the premium is still unpaid when the grace period ends. A lapsed policy can "
    "often be revived within a set time on payment of arrears and interest.",
    # longer than the 256-token limit, so truncation is covered too
    " ".join(
        f"Clause {n}: the customer must keep contact details current and must report any "
        f"unrecognised debit without delay."
        for n in range(1, 30)
    ),
]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="argot-labs/artha-embed-indianfs-v1")
    parser.add_argument("--name", default="argot-labs/artha-embed-indianfs-v1 (fp32, PyTorch, CPU)")
    parser.add_argument("--out", default="tests/fixtures/golden.json")
    args = parser.parse_args()

    model = SentenceTransformer(args.model, device="cpu", model_kwargs={"dtype": "float32"})
    model.max_seq_length = 256
    items = []
    # queries take the query prompt and documents none, as in training and evaluation
    for kind, prompt, texts in (("query", "query", QUERIES), ("document", None, DOCUMENTS)):
        vectors = model.encode(texts, prompt_name=prompt, normalize_embeddings=True, batch_size=1)
        for text, vector in zip(texts, vectors):
            items.append(
                {"text": text, "input_type": kind, "vector": [round(float(x), 6) for x in vector]}
            )
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps({"reference": args.name, "items": items}, ensure_ascii=False, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    print(f"{len(items)} items, {out.stat().st_size / 1024:.0f} kB -> {out}")


if __name__ == "__main__":
    main()
