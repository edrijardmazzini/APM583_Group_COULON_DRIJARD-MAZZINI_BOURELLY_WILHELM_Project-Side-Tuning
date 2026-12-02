#!/usr/bin/env python
"""Hook PreToolUse (Bash) : borne la sortie des commandes bavardes du projet.

Commandes visées : entraînements PCam (python -m scripts.demo_* / scripts.train_*),
pytest, scripts run_*.sh. La commande est réécrite en
    set -o pipefail; { <commande> ; } 2>&1 | tail -n 100
ce qui garde le code de sortie et seulement les 100 dernières lignes.

Ne réécrit pas : commandes déjà tronquées (| tail, | head), redirigées vers un fichier,
ou lancées en arrière-plan (run_in_background).

Fallback : toute erreur -> exit 0 sans sortie = commande inchangée, jamais bloquée.
Le hook ne prend aucune décision de permission (pas de permissionDecision).
"""
import json
import re
import sys

MAX_LINES = 100

TARGET = re.compile(
    r"(python(\.exe)?[\"']?\s+(-\S+\s+)*-m\s+(scripts\.(demo_|train_)|pytest))"
    r"|(\bpytest\b)"
    r"|(\brun_\w+\.sh\b)"
)
ALREADY_BOUNDED = re.compile(r"\|\s*(tail|head)\b|(^|[^0-9&])>\s*[^&\s]|\btee\b")


def rewrite(tool_input):
    """Renvoie le tool_input modifié, ou None s'il ne faut rien changer."""
    command = tool_input.get("command")
    if not isinstance(command, str) or not command.strip():
        return None
    if tool_input.get("run_in_background"):
        return None
    if not TARGET.search(command) or ALREADY_BOUNDED.search(command):
        return None
    new_input = dict(tool_input)
    new_input["command"] = (
        "set -o pipefail; { " + command.rstrip().rstrip(";") + " ; } 2>&1 | tail -n %d" % MAX_LINES
    )
    return new_input


def main():
    try:
        data = json.load(sys.stdin)
        if data.get("tool_name") != "Bash":
            return
        new_input = rewrite(data.get("tool_input") or {})
        if new_input is None:
            return
        json.dump(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "updatedInput": new_input,
                }
            },
            sys.stdout,
        )
    except Exception:
        # Ne jamais bloquer la commande : sortie vide, code 0.
        return


if __name__ == "__main__":
    main()
    sys.exit(0)
