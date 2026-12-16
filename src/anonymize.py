import copy


def anon_label(parsed):
    """A stable code such as 'Candidate 3F2A' (the same resume always gets the same code)."""
    return "Candidate " + parsed["candidate_id"].replace("-", "")[:4].upper()


def anonymize_results(results, parsed_by_file):
    """Copy the score results with names replaced by codes. The 'file' key is kept
    only so the app can look the resume up; it must not be displayed."""
    out = []
    for r in results:
        r2 = dict(r)
        r2["name"] = anon_label(parsed_by_file[r["file"]])
        out.append(r2)
    return out


def redact_parsed(parsed):
    """Return a copy of the parsed resume without identifying fields."""
    p = copy.deepcopy(parsed)
    p["contact"] = {"name": anon_label(parsed), "email": None, "phone": None,
                    "linkedin": None, "github": None}
    p["source_file"] = anon_label(parsed).replace(" ", "_").lower() + ".json"
    p["raw_text"] = "[hidden in anonymous mode]"
    return p