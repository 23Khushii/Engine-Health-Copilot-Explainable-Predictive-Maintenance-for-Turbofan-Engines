# Copilot tools (development)

Single-turn CLI: `python -m src.copilot.chat "Compare engines 81 and 34"`.
The rule router supports explicit engine IDs, comparison, history endpoints, SHAP, fleet summary, top 1–20 review candidates, and knowledge questions. Numerical facts bypass generation; the knowledge narrative is explicitly unverified and includes retrieved passages. The CLI uses observed FD001 test histories, not true RUL labels. No operational authorization, memory, general intent classifier, or semantic claim validation is provided. Live inference and Ollama require local artifacts. Tests use injected components.
