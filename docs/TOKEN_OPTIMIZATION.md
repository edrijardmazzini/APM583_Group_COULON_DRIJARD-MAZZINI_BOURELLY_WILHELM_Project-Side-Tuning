# Optimisation de la consommation de tokens Claude Code — projet side-tuning

Branche : `chore/token-optimization` (depuis `projet-pcam`), 2 décembre 2026.
Conventions : **mesuré** = compté sur les fichiers ou observé pendant un test ; **estimé** = caractères / 4 ;
**annoncé** = gain attendu, pas encore vérifié par `/context` ou `/usage`.

## 1. Point de départ (mesuré par `/context` et `/usage`, session de référence)
| Poste | Tokens |
|---|---|
| Messages (historique + sorties d'outils) | 87,7k |
| System tools | 30,8k |
| MCP tools chargés | 15,1k |
| System prompt | 10,1k |
| Skills (listing) | 10,0k |
| MCP server instructions | 3,5k |
| MCP tools différés (non chargés) | 203,1k (coût nul tant qu'ils ne sont pas chargés) |
| Total contexte | 157,1k / 1M |
| Session | 24 requêtes, 3 M cache read, 108k cache write, 2,01 $ |

`npx ccusage@latest daily` / `session` : **échec** (`Error: spawn UNKNOWN`, Node 24 sous Windows) → pas d'historique multi-jours.

## 2. Avant / après par poste
| Poste | Avant | Après | Statut |
|---|---|---|---|
| `CLAUDE.md` (chargé à chaque session) | 91 l, 8 094 car, ~2,0k tok | 45 l, 2 711 car, ~0,7k tok | mesuré (taille) |
| Descriptions des 2 skills projet (toujours listées) | 0 | ~0,18k tok | estimé |
| Corps des skills (`codebase-overview` ~1,25k, `run-pcam-experiment` ~0,5k) | inclus dans CLAUDE.md | chargés **seulement à la demande** | estimé |
| Descriptions des 3 sous-agents (toujours listées) | 0 | ~0,24k tok | estimé |
| **Total fixe ajouté par le dépôt** | **~2,0k** | **~1,1k** (−0,9k par session) | estimé |
| Sortie d'une commande bavarde (entraînement, pytest, `run_*.sh`) | illimitée (tqdm : centaines de lignes) | 100 dernières lignes max | **mesuré** : test réel 301 → 100 lignes |
| Exploration « où est défini X » | Grep/Read dans le contexte principal | sous-agent `explorer` (Haiku) : ~12k tok côté agent, ~20 lignes rendues | **mesuré** (1 test) |
| Lecture de logs / résultats | Read complet dans le contexte principal | sous-agent `log-analyzer` (Haiku) : ~13k tok côté agent, tableau de ~12 lignes rendu | **mesuré** (1 test) |
| Plugin `pyright-lsp` | — | ~0,6k tok seulement quand l'outil LSP est chargé (à la demande) ; aucune skill / MCP ajoutée | estimé |
| Skills des plugins d'org (finance, marketing, data, design, postiz, mintlify, cowork…) | ~6–8k par tour | inchangé — réglage global de l'app, à ta décision | annoncé |
| Connecteurs inutiles ici (Gmail, Drive, Notion, Claude Docs, computer-use, Chrome, Mintlify) | ~3,5k instructions + liste des outils différés | inchangé — réglage de l'app, à ta décision | annoncé : ~4–6k par tour |

Les tokens dépensés par les sous-agents (Haiku) sont facturés à part, mais à un tarif plus bas qu'Opus et **hors** du contexte principal relu à chaque tour.

## 3. Ce qui a été mis en place
| Élément | Fichier | Pourquoi |
|---|---|---|
| `CLAUDE.md` allégé + `# Compact instructions` | `CLAUDE.md` | Moins de texte relu à chaque tour ; `/compact` garde décisions, fichiers, état des runs, prochaines étapes |
| Skill `codebase-overview` | `.claude/skills/codebase-overview/SKILL.md` | Carte détaillée chargée seulement quand on cherche où est quoi, évite les explorations répétées |
| Skill `run-pcam-experiment` | `.claude/skills/run-pcam-experiment/SKILL.md` | Procédure d'entraînement (arrière-plan + log + `tail`) chargée seulement si besoin |
| Sous-agents `explorer`, `test-runner`, `log-analyzer` (Haiku) | `.claude/agents/*.md` | Isolent le travail bavard, ne renvoient qu'un résumé |
| Hook PreToolUse Bash | `.claude/hooks/truncate_output.py`, `.claude/settings.json` | Réécrit entraînements / pytest / `run_*.sh` en `set -o pipefail; { cmd ; } 2>&1 \| tail -n 100` (code de sortie conservé, jamais bloquant, aucune décision de permission) |
| Plugin `pyright-lsp` (projet) + `pyright` 1.1.414 (npm global, MIT) | `.claude/settings.json` (`enabledPlugins`) | Navigation exacte définitions / références ; coût de contexte quasi nul |

Commits : `4ff59ca` (Phase 1), `c9f4f56` (Phase 2), `14a3947` (Phase 3), `13283bc` (Phase 4), plus ce rapport.

## 4. Ce qui a été écarté
| Outil / levier | Raison |
|---|---|
| Statusline projet | `cship` (global) affiche déjà modèle + barre de contexte ; une statusline projet l'aurait remplacée |
| `.mcp.json` projet | Aucun serveur MCP propre au dépôt ; les connecteurs viennent de l'app desktop |
| graphify / Serena / Code Context Engine | 417 fichiers mais ~85 % upstream non modifié ; `explorer` a trouvé la réponse en 3 recherches |
| RTK | Le hook suffit (mesuré : 301 → 100 lignes) |
| Caveman | Pas de problème de longueur des réponses |
| Installer `pytest` dans `.venv` | Non demandé ; `test-runner` en aura besoin pour `tnt/test` |

## 5. Ce qu'il reste à faire de ton côté
1. **Désactiver dans l'app** les plugins d'org sans lien avec le projet (finance, marketing, data, design, postiz, mintlify, cowork-plugin-management, productivity) et, pour ce projet, les connecteurs Gmail, Google Drive, Notion, Claude Docs, computer-use, Claude in Chrome, Mintlify. C'est le plus gros gain fixe restant (annoncé ~10–14k par tour).
2. **Mesurer** : ouvrir une **nouvelle session** dans ce dépôt, faire une tâche équivalente (ex. « résume les résultats finaux et régénère les figures v3 »), puis lancer `/context` et `/usage`, et comparer aux chiffres de la section 1. Vérifier au passage que l'outil LSP répond (« aller à la définition de `PCAMDataset` »).

## 6. Tout annuler
```
git revert 13283bc 14a3947 c9f4f56 4ff59ca <commit-de-ce-rapport>
claude plugin uninstall pyright-lsp@claude-plugins-official --scope project
npm uninstall -g pyright
```
Ou simplement ne pas fusionner la branche `chore/token-optimization`. Les plugins / connecteurs désactivés dans l'app se réactivent au même endroit.

## 7. Trois habitudes à changer
1. **`/clear` entre deux tâches sans rapport.** Chaque requête relit tout le contexte : la session de référence a relu 3 M tokens pour 24 requêtes.
2. **`/compact` ciblé** quand une tâche s'étire, avec une consigne : `/compact garde les décisions, fichiers modifiés et prochaines étapes`. La section `# Compact instructions` de `CLAUDE.md` fait le reste.
3. **Adapter modèle et effort à la tâche.** Le réglage global est `opus[1m]` + effort `high`. Pour ce projet (scripts courts, figures, lecture de résultats), `/effort` plus bas ou Sonnet suffit souvent ; garder Opus/high pour la conception ou le débogage difficile.
