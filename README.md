# Wie groß muss das Strafgewicht sein? – Streamlit-Demo

**[→ Demo live ausprobieren](https://sebastianhanisch-qubo-strafgewicht-demo.streamlit.app/)**

Stück 2 der Linie **„Ising und QUBO“** in der „Konzepte“-Reihe für die Website „Sebastian Hanisch – Operations Research und Machine Learning“. Wer eine Aufgabe mit
Nebenbedingung als Energiefunktion schreibt (als QUBO oder Ising-Modell, siehe `ising-qubo-demo`), bestraft jede Verletzung mit dem **Strafgewicht** (*penalty weight*) A.
Diese Demo bestimmt für jede Instanz die **exakte untere Schranke A\*** und misst daran, wie gut Faustregeln sie treffen, was ein zu großes A einer Suche kostet und was
Rauschen daran ändert. Vehikel: unabhängige Menge (ungewichtet und gewichtet), Bisektion und Rucksack mit Schlupfbits; dazu fünf erfundene Handbeispiele, per Hand nachgerechnet.

Repository: `github.com/sebastianhanisch-net/qubo-strafgewicht-demo`.

## Kernfrage

**Ab welchem Strafgewicht A sind alle Grundzustände (*ground states*, Zustände kleinster Energie) zulässig und optimal, und was kostet jedes A darüber?**

**Wer eine Aufgabe mit Nebenbedingung als Energiefunktion schreibt, bestraft jede Verletzung mit dem Strafgewicht A. Es gibt eine exakte untere Schranke A\*: darüber sind alle energieärmsten Zustände zulässig und optimal, darunter gewinnt Unzulässiges. Faustregeln treffen A\* je Problem verschieden: Bei ungewichteten unabhängigen Mengen (n = 14 und 18, mittlerer Grad 2 und 4) ist der größte Koeffizient S in 0,84 der Instanzen (je Zelle 0,68 bis 0,95) genau A\* (Gleichstand); bei Bisektion (n = 14 und 18) liegt S im Median beim 10,0-Fachen von A\*, beim Rucksack (n = 14 und 30, Gewichte 1 bis 15) beim 26,7-Fachen (je Zelle 7,5 bis 17,0 bzw. 20,0 bis 36,0; der Rucksack-Wert hängt von der Gewichtseinheit ab). Für die drei Aufgaben der Demo gilt A\* ≤ S (Reparaturargument, Beweisskizze in der Mathematischen Formulierung), also genügt jedes A > S; für andere Aufgaben folgt daraus nichts. Nach oben gibt es für die Grundzustände keine Schranke; für Annealing und Tabu (diese Instanzen, dieses Budget) gibt es Kosten: bei A = 20 A\* fällt Annealing mit festen Temperaturfaktoren (Temperatur = Faktor × Skala u, und u wächst mit A) auf 0,004 (gewichtete unabhängige Menge) und 0,050 (Bisektion); bei gleichbleibender absoluter Temperatur sind es 0,875 und 0,000. Tabu hält die Bisektion (1,000), fällt aber bei der unabhängigen Menge von 0,942 (bei 1,5 A\*) auf 0,287 (0,558 neu abgestimmt); mit diesem Raster holt neu abgestimmtes Annealing den Verlust nur bei der unabhängigen Menge zurück (0,935; Bisektion 0,106). Zufallsinstanzen, n ≤ 40, 12 je Suchzelle.**

Gegenlage: Bei 1,5 A\* erreichen alle fünf gemessenen Einstellungen (einschließlich des Strohmanns „Standard“) in Bisektion (n = 24) und gewichteter unabhängiger Menge (n = 40) 0,823 bis 1,000 (Standardfehler bis 0,07); der Rucksack mit n = 20 ist für diese Heuristiken mit diesem Budget schon dort kaum zu lösen (höchstens 0,254; der Rucksack selbst ist exakt leicht lösbar), über den Einfluss von A lässt sich daraus nichts sagen. Unter Rauschen (σ = 0,03, eine Annahme, bezogen auf den größten programmierten Koeffizienten, der mit A wächst) schadet großes A in 3 von 4 Problem-Modell-Fällen deutlich (Treffer bei F = 32: 0,059 / 0,007 / 0,001 / 0,002 für gewichtete Menge QUBO, gewichtete Menge Ising, Bisektion QUBO, Bisektion Ising); bei festem Pegel σ·S bleibt der Treffer bei F = 32 dagegen bei 0,985 / 0,795 / 0,829 / 0,256. Bei Bisektion mit Rauschen auf den QUBO-Koeffizienten ist der Treffer unter dieser Normierung schon am sauberen Rand fast null (höchstens 0,040).

## Befunde und Korrekturen gegenüber dem Plan

Alles wurde im Bau mit den Modulen der Demo neu gemessen (Mess-Seeds ab 100000, Abstimm-Seeds ab 9000, Entscheidungsregeln vorab im Kopf der Messwerkzeuge). Geänderte Aussagen zuerst:

1. **Tabu bei der unabhängigen Menge.** Der Plan nannte „Tabu verliert die Hälfte (0,517)“ ohne zwischen Varianten zu unterscheiden. Gemessen: Tabu mit fester Dauer (bei 2 A\* abgestimmt) fällt von 0,942 (1,5 A\*) auf 0,287 (20 A\*), mit neu abgestimmter Dauer auf 0,558. Das Verdikt „fällt“ bleibt, die Zahl in der Kernbotschaft ist neu.
2. **Annealing, abgestimmt, unabhängige Menge.** Plan: „fällt wenig“. Gemessen: 0,987 → 0,935, die Änderung liegt innerhalb von zwei kombinierten Standardfehlern, das Verdikt heißt jetzt „kein erkennbarer Unterschied“.
3. **Faustregel A = S aus Sicht der Suche.** Plan (unabhängige Menge SA 0,971, Tabu 0,981; Bisektion SA abgestimmt 0,102, fest 0,058, Tabu 1,000), neu 0,987 / 0,987 / 0,969 und 0,035 / 0,060 / 1,000. Der Sinn bleibt: „im Grundzustand zulässig und optimal“ heißt nicht „für ein Suchverfahren brauchbar“ (Bisektion bei A = S: Annealing höchstens 0,060).
4. **Schlupf, begrenzte Kodierung.** Plan: „mehr Grundzustände als optimale Auswahlen in höchstens 0,02“ (100 Instanzen je Anteil). Neu mit 20000 Instanzen je Anteil: 0,009 / 0,030 / 0,001 (Budgetanteil 0,3 / 0,5 / 0,7). Unär: 0,169 / 0,252 / 0,358 gegen Plan 0,171 / 0,254 / 0,366 (Abweichung 0,57 / 0,38 / 1,75 Standardfehler; das ist kein Widerspruch).
5. **Zellwerte der ungewichteten unabhängigen Menge** (Anteil mit A\* = S): 0,683 bis 0,950 je Zelle (Plan 0,733 bis 0,950); gepoolt 0,838. Standardfehler je Zelle etwa 0,05, die Aussage bleibt.
6. **Zahlen der Faustregeltabelle:** ok(A = S) ungewichtet 0,163 (Plan 0,158), gewichtet 0,963 (Plan 0,975); Median S ÷ A\* für den Rucksack 26,67 (Plan 26,19). Die Entscheidungsregel der Planung („kein Unterschied je Problem ⇒ Reiter in Stück 5“) wird nicht ausgelöst: Unterschied der Anteile 0,84 gegen Schwelle 0,30, Verhältnis der Überschüsse 26,7 gegen Schwelle 3. Das Stück bleibt ein eigenes Stück.
7. **Gewichtseinheit (B5):** ok(¼ v_max) 0,622 (Einheit 1) und 1,000 (Einheiten 2 bis 4) gegen Plan 0,630; Gewichte 1 bis 15: 0,897 (Plan 0,903). A\*(k) = A\*(1) ÷ k² gilt in allen 2000 Instanzen exakt. Offen bleibt, warum ein größerer Gewichtsbereich bei Einheit 1 dasselbe bewirkt.
8. **Rauschen (σ = 0,03):** bester Treffer bei sauberem Grundzustand 0,981 (Menge, QUBO; Plan 0,985), 0,730 (Menge, Ising; Plan 0,717), 0,040 (Bisektion, QUBO; Plan 0,036), 0,906 (Bisektion, Ising; Plan 0,909). Die vier Urteile gelten wie geplant.
9. **Suchkosten Bisektion, Abstimmung bei A = 20 A\*:** 0,050 → 0,106, kein erkennbarer Unterschied (wie geplant). **Rucksack n = 20:** schon bei 1,5 A\* höchstens 0,254 (Plan 0,165), bei A = S höchstens 0,008: für diese Einstellungen und dieses Budget nicht auswertbar, keine Aussage über A beim Rucksack-Annealing.
10. Randzellen: Bei A = 100 A\* liegt die abgestimmte Einstellung am Rand des Rasters; die Tabelle markiert solche Werte mit `*` als Untergrenze.
11. **Geändert nach der unabhängigen Aussagenprüfung (2026-12-14), Garantie:** Die frühere Aussage, 1,5 S liege nur in den gemessenen Zufallsinstanzen immer über A\* und eine Garantie gebe es nicht, war falsch: für die drei Aufgaben gilt A\*roh ≤ S beweisbar (Reparaturargument, Abschnitt Modell), `tests/test_claims.py` prüft es an den Handbeispielen und an Zufallsinstanzen in voller Aufzählung.
12. **Geändert nach der Aussagenprüfung, Annealing:** „festes Annealing fällt auf 0,004“ gilt für feste Temperaturfaktoren; die Temperatur ist Faktor × u(A) und wächst mit A. Bei gleichbleibender absoluter Temperatur liegt die gewichtete unabhängige Menge bei 20 A\* bei 0,875 (statt 0,004), die Bisektion bei 0,000 (statt 0,050). Deutung: Der Einbruch der unabhängigen Menge hängt an der mitwachsenden Temperaturskala (die Gegenprobe zeigt es an diesen 12 Instanzen); bei der Bisektion bleibt er bei festen Temperaturen bestehen.
13. **Geändert nach der Aussagenprüfung, Rauschen:** „großes A schadet in 3 von 4 Fällen“ gilt für die Normierung σ·c_max, und c_max wächst mit A. Bei festem Pegel σ·S liegt der Treffer bei F = 32 bei 0,985 / 0,795 / 0,829 / 0,256 (gewichtete Menge QUBO / Ising, Bisektion QUBO / Ising) statt bei 0,059 / 0,007 / 0,001 / 0,002 und fällt nicht mit A. Die Normierung wirkt in allen vier Fällen, nicht nur bei Bisektion/QUBO. Ob reale Hardware den Pegel eher mit c_max oder fest hat, sagt die Demo nicht.
14. **Geändert nach der Aussagenprüfung, Rucksack und Mediane:** „der Rucksack ist kaum lösbar“ gilt nur für die beiden Heuristiken mit diesem Budget (der Rucksack ist exakt leicht lösbar). Die Mediane 10,0 und 26,7 sind über zwei Größen gepoolt (je Zelle 7,5 bis 17,0 bzw. 20,0 bis 36,0) und beim Rucksack gilt A\*(k) = A\*(1) ÷ k², das Verhältnis S ÷ A\* wächst also mit k² (Experiment 2); der Wert 0,84 ist ein Mischwert aus n = 14 und 18 und mittlerem Grad 2 und 4 (je Zelle 0,68 bis 0,95).

## Modell

Gesucht ist ein Zustand x ∈ {0,1}ⁿ mit kleinstem Zielwert f(x) unter pen(x) = 0; mit Strafgewicht A ≥ 0 wird E(x) = f(x) + A·pen(x) minimiert. Sei opt der kleinste Zielwert unter pen = 0. Dann ist
A\*roh = max über alle x mit pen(x) > 0 von (opt − f(x)) ÷ pen(x) und A\* = max(0, A\*roh). **Satz** (die Tests zählen ihn je Instanz an der vollen Aufzählung nach): für A ≥ 0 sind alle Grundzustände zulässig und
optimal genau dann, wenn A > A\*roh; bei A = A\*roh > 0 gibt es einen Gleichstand mit einem unzulässigen Grundzustand, darunter gewinnt Unzulässiges; bei A\*roh = 0 genügt jedes A > 0 (bei A = 0 Gleichstand);
bei A\*roh < 0 jedes A ≥ 0. Nach oben gibt es für die Grundzustände keine Schranke; für Annealing und Tabu (diese Instanzen, dieses Budget) gibt es Kosten (Experiment 4). Die Aufgaben: unabhängige Menge (f = minus Gewichtssumme, pen = Zahl gewählter Kanten), Bisektion (f = Schnittkanten, pen = (Σx − n/2)²),
Rucksack (pen = (W − C)² für ein Gesamtgewicht W über dem Budget C, minimiert über die Schlupfbits; Kodierungen binär, begrenzt, unär). Skala S: größter Koeffizient der Zielfunktion (unabhängige Menge w_max, Bisektion max(Δ, 2), Rucksack v_max).
Formeln und Beweisskizze: Expander „📐 Mathematische Formulierung“ in der App.

**A\*roh ≤ S für die drei Aufgaben (Reparaturargument).** Zu jedem unzulässigen Zustand x gibt es einen zulässigen Zustand x′, der mit m(x) ≤ pen(x) Reparaturschritten erreicht wird und dessen Zielwert um höchstens S je Schritt schlechter ist;
dann gilt opt − f(x) ≤ f(x′) − f(x) ≤ S·m(x), also (opt − f(x)) ÷ pen(x) ≤ S·m(x) ÷ pen(x) ≤ S und damit A\*roh ≤ S. Unabhängige Menge: je verletzter Kante einen Endknoten entfernen (e Kanten, pen = e, m ≤ e, jeder Schritt kostet
höchstens w_max). Bisektion: bei Abweichung d von der halben Knotenzahl d Knoten umlegen (pen = d², m = d ≤ d², jeder Wechsel ändert die Schnittkantenzahl um höchstens Δ, den größten Grad; Δ ≤ max(Δ, 2) = S).
Rucksack mit ganzzahligen Gewichten ≥ 1: bei Überschuss d höchstens d Gegenstände entfernen (pen = d², m ≤ d ≤ d², jeder Schritt kostet höchstens v_max). Jedes A > S genügt damit für diese drei Aufgabenfamilien,
auch 1,5 S und 2 S; bei der ungewichteten unabhängigen Menge tritt A\* = S auf (Handbeispiel D, 0,84 der Zufallsinstanzen), die Schranke ist dort scharf; bei Bisektion und Rucksack liegt A\* in den gemessenen Zufallsinstanzen weit darunter. Für andere Aufgaben, Strafterme und Skalen folgt daraus nichts.

## Methodik

* **A\* je Instanz (live):** Aufzählung aller 2ⁿ Zustände (n ≤ 20) beziehungsweise, beim Rucksack, eine Tabelle über das Gesamtgewicht (pseudopolynomiell); alles in exakten Brüchen (`fractions.Fraction`). Gemessen: Analyse bei n = 20 etwa 0,5 s (unabhängige Menge und Bisektion), 0,18 s (Rucksack), gemessen mit `tools/qsg_zeit_live.py`, Median von 5 Läufen; in der Cloud ist mit dem 2- bis 3-Fachen zu rechnen.
* **Faustregeln (eingefroren):** A = S, 1,5 S, 2 S, Spanne (Summe der Beträge der Zielkoeffizienten) gegen A\* auf Zufallsinstanzen; `tools/qsg_make_tables.py faust`.
* **Schlupf:** die Zahl der Grundzustände je optimaler Auswahl ist die Zahl der Schlupfbelegungen mit passender Summe (gezählt); in den Tests an der vollen Aufzählung über Auswahl und Schlupf nachgerechnet. „Schlupf-Vielfachheit“ = Grundzustände ÷ optimale Auswahlen (nicht „Entartung“: das Wort gehört der ersten Demo der Linie).
* **Suchkosten (eingefroren):** Annealing (*simulated annealing*) und Tabu-Suche (*tabu search*) aus `qsg_anneal.py` (Kopie aus `qubo-annealing-exakt-demo`), Budget 1000·n_q Bewertungen der Energieänderung je Lauf, 12 Auswertungsinstanzen mit je 40 Läufen; Abstimmung auf 5 anderen Instanzen mit je 12 Läufen (36 Paare für Annealing, 5 Tabu-Dauern). Wahrheit: scipy `milp` und ein eigener zweiter exakter Löser mit A\* nach Dinkelbach (unabhängige Menge), Aufzählung (Bisektion), Tabelle (Rucksack). A = f · max(A\*, 0,25) für f = 1,05; 1,5; 2; 5; 20; 100 sowie die Regeln A = S und A = Spanne; „fest“ bei f = 2 abgestimmt, „Standard“ (Annealing 1,0 und 0,1, Tabu-Dauer 0,2 n) ist ein Strohmann. **Beim Annealing sind die Temperaturen Faktor × Skala u** (u = mittlere Zeilenbetragssumme der Kopplungsmatrix plus |g| der Ising-Form), und u wächst mit A: „fest“ heißt feste Faktoren, nicht feste Temperaturen. Werkzeug: `tools/qsg_make_suche.py`.
* **Gegenprobe absolute Temperatur (eingefroren):** dieselben Instanzen, Läufe und dieselbe feste Einstellung bei A = 20 A\*, aber die Temperaturen sind Faktor × u(2 A\*), also die absoluten Temperaturen bei 2 A\* (unabhängige Menge und Bisektion; Rucksack nicht, dort ist schon bei 1,5 A\* nichts auswertbar). Werkzeug: `tools/qsg_make_abs.py`.
* **Rauschen (eingefroren):** σ = 0,01 und 0,03 sind **Annahmen**, relativ zum größten programmierten Koeffizienten c_max, und c_max wächst mit A (der Rauschpegel σ·c_max also ebenfalls); n = 14, 100 Instanzen, 10 Ziehungen; Treffer = Grundzustand der verrauschten Aufgabe ist zulässig und optimal; F = A ÷ S im Faktor-2-Gitter 1/16 bis 32. Werkzeug: `tools/qsg_make_tables.py rauschen`.
* **Gegenprobe fester Rauschpegel (eingefroren):** dieselben Instanzen, Zufalls-Seeds und Ziehungen, aber der Pegel ist σ·S (S unabhängig von A) statt σ·c_max. Werkzeug: `tools/qsg_make_tables.py rauschen_s`.

## Befunde (gemessen, keine Behauptungen)

Jede Zahl steht in der genannten Datei und wird von `tests/test_claims.py` aus den Datendateien neu gesetzt und wörtlich in dieser Tabelle gesucht; Stichproben rechnet der Test aus den Erzeugern nach.

| Frage | Befund | Datei |
|---|---|---|
| Anteil der Instanzen mit A* = S, ungewichtete unabhängige Menge (n = 14 und 18, mittlerer Grad 2 und 4; gepoolt; je Zelle) | 0,838 (0,683 bis 0,950) | `daten/qsg_faust.json` |
| Anteil mit A = S über A*: ungewichtete Menge / gewichtete Menge / Bisektion / Rucksack | 0,163 / 0,963 / 1,000 / 1,000 | `daten/qsg_faust.json` |
| Anteil mit A = 1,5 S über A*: dieselben vier | 1,000 / 1,000 / 1,000 / 1,000 | `daten/qsg_faust.json` |
| Median S ÷ A* (A = S ist so viel mal A*; gepoolt über n = 14 und 18, Rucksack n = 14 und 30, Gewichte 1 bis 15): dieselben vier | 1,00 / 1,67 / 10,00 / 26,67 | `daten/qsg_faust.json` |
| Rucksack, Anteil mit A = ¼ v_max über A*: Einheit 1 / 2 / 3 / 4; Gewichte 1 bis 15 | 0,622 / 1,000 / 1,000 / 1,000; 0,897 | `daten/qsg_skala.json` |
| Schlupf, Budgetanteil 0,3: Anteil mit mehr Grundzustände als optimale Auswahlen, unär / begrenzt / binär | 0,169 / 0,009 / 0,000 | `daten/qsg_entartung.json` |
| Schlupf, Budgetanteil 0,5: Anteil mit mehr Grundzustände als optimale Auswahlen, unär / begrenzt / binär | 0,252 / 0,030 / 0,000 | `daten/qsg_entartung.json` |
| Schlupf, Budgetanteil 0,7: Anteil mit mehr Grundzustände als optimale Auswahlen, unär / begrenzt / binär | 0,358 / 0,001 / 0,000 | `daten/qsg_entartung.json` |
| Suchkosten unabhängige Menge (n = 40), bei 1,5 A*: Annealing abgestimmt / fest / Standard, Tabu fest / abgestimmt | 0,987 / 0,987 / 0,877 / 0,942 / 0,933 | `daten/qsg_suche_mis.json` |
| Suchkosten unabhängige Menge (n = 40), bei 5 A*: Annealing abgestimmt / fest / Standard, Tabu fest / abgestimmt | 0,902 / 0,344 / 0,040 / 0,288 / 0,567 | `daten/qsg_suche_mis.json` |
| Suchkosten unabhängige Menge (n = 40), bei 20 A*: Annealing abgestimmt / fest / Standard, Tabu fest / abgestimmt | 0,935 / 0,004 / 0,002 / 0,287 / 0,558 | `daten/qsg_suche_mis.json` |
| Suchkosten unabhängige Menge (n = 40), bei A = S (Median A ÷ A* 1,4): Annealing abgestimmt / fest, Tabu fest | 0,987 / 0,987 / 0,969 | `daten/qsg_suche_mis.json` |
| Suchkosten Bisektion (n = 24), bei 1,5 A*: Annealing abgestimmt / fest / Standard, Tabu fest / abgestimmt | 0,944 / 0,963 / 0,823 / 1,000 / 1,000 | `daten/qsg_suche_bisect.json` |
| Suchkosten Bisektion (n = 24), bei 5 A*: Annealing abgestimmt / fest / Standard, Tabu fest / abgestimmt | 0,610 / 0,675 / 0,219 / 1,000 / 1,000 | `daten/qsg_suche_bisect.json` |
| Suchkosten Bisektion (n = 24), bei 20 A*: Annealing abgestimmt / fest / Standard, Tabu fest / abgestimmt | 0,106 / 0,050 / 0,025 / 1,000 / 1,000 | `daten/qsg_suche_bisect.json` |
| Suchkosten Bisektion (n = 24), bei A = S (Median A ÷ A* 12,5): Annealing abgestimmt / fest, Tabu fest | 0,035 / 0,060 / 1,000 | `daten/qsg_suche_bisect.json` |
| Suchkosten Rucksack (n = 20), bei 1,5 A*: Annealing abgestimmt / fest, Tabu fest | 0,254 / 0,152 / 0,206 | `daten/qsg_suche_knap.json` |
| Rauschen σ = 0,03, Gewichtete unabhängige Menge, QUBO: bester Treffer bei sauberem Grundzustand (F); Treffer bei F = 32; Urteil | 0,981 (F = 1); 0,059; fenster, schadet_deutlich | `daten/qsg_rauschen.json` |
| Rauschen σ = 0,03, Gewichtete unabhängige Menge, Ising: bester Treffer bei sauberem Grundzustand (F); Treffer bei F = 32; Urteil | 0,730 (F = 1); 0,007; kein_fenster, schadet_deutlich | `daten/qsg_rauschen.json` |
| Rauschen σ = 0,03, Bisektion, QUBO: bester Treffer bei sauberem Grundzustand (F); Treffer bei F = 32; Urteil | 0,040 (F = 1/2); 0,001; rauschen_dominiert, schadet_schwach | `daten/qsg_rauschen.json` |
| Rauschen σ = 0,03, Bisektion, Ising: bester Treffer bei sauberem Grundzustand (F); Treffer bei F = 32; Urteil | 0,906 (F = 1/2); 0,002; kein_fenster, schadet_deutlich | `daten/qsg_rauschen.json` |
| Rauschen σ = 0,03 bei festem Pegel σ·S statt σ·c_max (Gegenprobe), Treffer bei F = 32: gewichtete Menge QUBO / gewichtete Menge Ising / Bisektion QUBO / Bisektion Ising | 0,985 / 0,795 / 0,829 / 0,256 | `daten/qsg_rauschen_s.json` |
| Annealing fest bei 20 A*, gewichtete unabhängige Menge (n = 40): mit festen Temperaturfaktoren / mit absoluter Temperatur (die der festen Einstellung bei 2 A*) | 0,004 / 0,875 | `daten/qsg_suche_abs.json` |
| Annealing fest bei 20 A*, Bisektion (n = 24): mit festen Temperaturfaktoren / mit absoluter Temperatur (die der festen Einstellung bei 2 A*) | 0,050 / 0,000 | `daten/qsg_suche_abs.json` |
| Skala u des Annealings, Median u(20 A*) ÷ u(2 A*): unabhängige Menge / Bisektion | 10,9 / 11,6 | `daten/qsg_suche_abs.json` |

Handbeispiele (erfunden, von Hand nachgerechnet, in `tests/test_probleme.py`, `tests/test_verdicts.py`, `tests/test_oracle_qubo_strafgewicht.py`): Pfad mit Gewichten 3, 4, 3 hat A\* = 2 (bei A = 2 Gleichstand zwischen {1, 3} und {1, 2, 3}, bei A = 3/2 gewinnt {1, 2, 3});
zwei Dreiecke mit Brücke (Bisektion) haben A\* = 1/9; der Rucksack mit vier Gegenständen hat A\* = 2 in allen drei Kodierungen und bei A = 3 einen (binär), einen (begrenzt) beziehungsweise neun (unär) Grundzustände; eine Kante hat A\* = 1 = S; zwei getrennte Kanten haben A\*roh = 0.

## Ehrliche Grenzen

* **Zufallsinstanzen, n ≤ 40, 12 Instanzen je Suchzelle:** Standardfehler der Suchkosten bis 0,10; andere Aufgabenfamilien und Größen sind nicht gemessen, die Aussagen gelten für diese Erzeuger und dieses Budget (1000·n_q Bewertungen je Lauf).
* **Rucksack, n = 20 (27 Binärvariablen):** schon bei 1,5 A\* erreicht keine der gemessenen Einstellungen (Annealing abgestimmt, fest, Standard; Tabu fest, abgestimmt; Budget 1000·n_q Bewertungen) mehr als 0,254; der Rucksack ist exakt leicht lösbar (Tabelle über das Gesamtgewicht, A\* in etwa 0,18 s, siehe Methodik), schwach sind diese Heuristiken mit Einzelflips. Über den Einfluss von A beim Rucksack-Annealing sagt die Demo nichts.
* **Annealing-Temperatur:** die Temperaturen sind Faktor × Skala u, und u wächst mit A (Median u(20 A\*) ÷ u(2 A\*): 10,9 bei der unabhängigen Menge, 11,6 bei der Bisektion). Die „festen“ Einstellungen der Suchmessung halten die Faktoren fest; bei absolut gleicher Temperatur liegt die unabhängige Menge bei 20 A\* bei 0,875, die Bisektion bei 0,000 (12 Instanzen, Standardfehler 0,042 bzw. 0,000).
* **Abstimmung:** bei A = 100 A\* liegt die abgestimmte Einstellung am Rand des Rasters; der Wert ist eine Untergrenze (in der App mit `*` markiert).
* **Rauschen:** σ ist eine Annahme, keine Hardwaremessung; n = 14; das „Fenster“ ist ein Rasterpunkt des Faktor-2-Gitters, seine Breite ist nicht gemessen. Der Pegel σ·c_max wächst mit A, weil c_max mit A wächst (bei Bisektion mit Rauschen auf den QUBO-Koeffizienten bestimmt die Strafdiagonale A·(1 − n) den größten Koeffizienten); das gilt für alle vier Fälle. Bei festem Pegel σ·S fällt der Treffer bei F = 32 nicht (Gegenprobe, Befund 13); welche der beiden Normierungen zu realer Hardware passt, ist offen.
* **Live nur bis n = 20** (Aufzählung); darüber braucht A\* ein exaktes Verfahren oder eine Heuristik.
* **Garantie nur für diese drei Aufgaben:** A\*roh ≤ S gilt für unabhängige Menge, Bisektion und Rucksack (ganzzahlige Gewichte ≥ 1) beweisbar (Reparaturargument, Abschnitt Modell), also genügt jedes A > S, auch 1,5 S und 2 S. Für andere Aufgaben, Strafterme und Skalen folgt daraus nichts; die hinreichenden Schranken aus der Literatur (Lucas 2014) sind nicht scharf. Die Demo zeigt in Experiment 2 nur, wie weit A = S in den gemessenen Zufallsinstanzen über A\* liegt.

## Nicht geprüft

* Die Literaturangaben unten sind nur mit der genannten Lesestufe geprüft (nichts im Volltext); vor einer Veröffentlichung am Original prüfen, besonders Alessandroni u. a. 2026.
* Die Laufzeiten in der Cloud sind nicht gemessen (nur geschätzt: 2- bis 3-mal langsamer als lokal).
* Die App wurde mit Streamlits `AppTest` geprüft, nicht im Browser; die Darstellung der Diagramme (Achsen, Farben, Beschriftungen auf kleinen Bildschirmen) ist nicht von Hand angesehen.
* Die Suchkosten wurden nicht mit weiteren Seeds wiederholt; die Messdateien lassen sich mit `--check` neu erzeugen und vergleichen.

## Literatur (mit Lesestufe: T = Teile, K = Kurzfassung)

* A. Lucas, „Ising formulations of many NP problems“, *Frontiers in Physics* 2 (2014), Artikel 5 (Stufe T): hinreichende Bedingungen für das Strafgewicht je Problem, nicht scharf.
* Alessandroni u. a. 2026, „Scalable Determination of Penalization Weights for Constrained Optimizations on Approximate Solvers“, arXiv:2604.02416 (Stufe K, **vor Veröffentlichung am Original prüfen**): die für Gibbs-Löser beste Gewichtswahl im Voraus zu bestimmen ist schwer; A\* ist etwas anderes.
* Ayodele, „Penalty Weights in QUBO Formulations: Permutation Problems“, EvoCOP 2022, arXiv:2206.11040 (Stufe K): zu kleines A liefert unzulässige Ergebnisse, zu großes A langsame Konvergenz der Löser.

## Urheberschaft

Idee, Modell, Code und Erklärtexte sind KI-gestützt entstanden (Claude); die Prüfung läuft automatisiert (Tests, unabhängige Rechenwege, Neumessung der Tabellen) und über Stichproben.

## Abgrenzung

* `hart-gegen-weich-demo` ([github.com/sebastian-hanisch/hart-gegen-weich-demo](https://github.com/sebastian-hanisch/hart-gegen-weich-demo)): dort ist die Untergrenze ein Multiplikator λ\* (Gleitkomma, Steifheit des Lösers); hier ist es ein Strafgewicht mit quadratischer Strafe, Grundzustandsmenge und Schlupfbits.
* `lexikographisch-demo` ([github.com/sebastian-hanisch/lexikographisch-demo](https://github.com/sebastian-hanisch/lexikographisch-demo)): Rangfolge statt Gewichtung.
* `kardinalitaet-kodieren-demo` ([github.com/sebastian-hanisch/kardinalitaet-kodieren-demo](https://github.com/sebastian-hanisch/kardinalitaet-kodieren-demo)): die Kodierung der Bedingung selbst.
* `straf-barriere-demo` ([github.com/sebastian-hanisch/straf-barriere-demo](https://github.com/sebastian-hanisch/straf-barriere-demo)): das klassische Strafverfahren der kontinuierlichen Optimierung mit wachsendem Gewicht; hier ist die Aufgabe diskret und A\* exakt bestimmbar.

## Tests

229 Tests in `tests/` (Laufzeit seriell etwa 40 s): Handbeispiele von Hand nachgerechnet, Reparaturargument und A\*roh ≤ S an den Handbeispielen und an 40 Zufallsinstanzen in voller Aufzählung, Gegenproben (fester Rauschpegel, absolute Annealing-Temperatur) aus den Daten und neu gerechnet, Orakel (A\* per Aufzählung gegen Halbieren über A und `milp`; QUBO und Ising gegen die Definition in allen Zuständen; Schlupf-Vielfachheit gegen die volle Aufzählung über Auswahl und Schlupfbits; A\*(k·w, k·C) = A\*÷k²; Eigenschaftstests), alle Zweige der Verdikte (gegen die Aufzählung der Grundzustände an einem A-Gitter), jede Voreinstellung (das Verdikt passt zum Titel), Aussagen (`tests/test_claims.py`: jede Zahl dieser README und der App aus den Daten, Stichproben aus den Erzeugern), Kopien der Module (`tests/test_kopien.py`), Oberfläche (AppTest: jeder Button, jeder Regler an beiden Grenzen), Footer, Laufzeit-Importe.

## Dateistruktur

| Datei | Zweck |
|---|---|
| `app.py` | Streamlit-App |
| `qsg_probleme.py` | Aufgaben (unabhängige Menge, Bisektion, Rucksack), Zielwert und Strafe je Zustand, Aufzählung der Grundzustände, QUBO-Koeffizienten mit Schlupf, Handbeispiele, Zufallserzeuger |
| `qsg_threshold.py` | A\* exakt (Aufzählung, Rucksack-Tabelle), Stufentabelle |
| `qsg_slack.py` | Schlupf-Vielfachheit je Kodierung |
| `qsg_rules.py` | Faustregeln und ihre Statistik |
| `qsg_noise.py` | Rauschmodell (QUBO und Ising) |
| `qsg_evaluation.py` | Verdikte (reine Funktionen) und Auswertung einer Einstellung |
| `qsg_texte.py`, `qsg_daten.py` | Kernbotschaft und Zahlen aus den Datendateien; Lader für `daten/` |
| `qsg_constants.py`, `qsg_presets.py`, `qsg_layout.py`, `qsg_visualization.py` | Konstanten und Voreinstellungen; Regler, Permalink, aktives Preset; fester Kopf; Plotly-Abbildungen |
| `qsg_rng.py`, `qsg_model.py` | Kopien aus `ising-qubo-demo` (`isq_rng.py`, `isq_model.py`) bis aufs Präfix; Zufall (SplitMix64) und Matrixform |
| `qsg_anneal.py` | Kopie aus `qubo-annealing-exakt-demo` (`qae_anneal.py`) bis aufs Präfix; nur für die Messung der Suchkosten |
| `daten/` | eingefrorene Messungen: `qsg_faust.json`, `qsg_skala.json`, `qsg_entartung.json`, `qsg_rauschen.json`, `qsg_rauschen_s.json`, `qsg_suche_mis.json`, `qsg_suche_bisect.json`, `qsg_suche_knap.json`, `qsg_suche_abs.json` |
| `tools/qsg_make_tables.py`, `tools/qsg_make_suche.py`, `tools/qsg_make_abs.py` | Messwerkzeuge mit vorab festgelegten Entscheidungsregeln im Kopf; `--check` rechnet neu und vergleicht |
| `tools/qsg_finde_seeds.py`, `tools/qsg_zeit_live.py`, `tools/qsg_zeige_*.py` | Seeds der Voreinstellungen, Live-Laufzeit, Anzeige der Daten und Texte |
| `tests/` | siehe oben |
| `requirements.txt`, `requirements-dev.txt` | Laufzeit (streamlit, numpy, plotly); dazu pytest und scipy |
| `.streamlit/config.toml`, `.github/workflows/tests.yml`, `.gitignore` | Streamlit-Einstellungen, CI, Ausschlüsse |

## Bewusst nicht umgesetzt

* Kein PDF-Export, keine Hardware- oder Quantenaussage (die Demo misst klassische Suchverfahren und eine angenommene Rauschstärke).
* Kein „optimales A für Gibbs-Löser“ (das ist nach Alessandroni u. a. 2026 für diese Löser schwer; hier wird nur die exakte Untergrenze der Grundzustände bestimmt).
* Keine Suche nach A\* für n > 20 und kein Rucksack-Annealing mit Aussage über A.

## Lokal ausführen

```bash
pip install -r requirements-dev.txt
streamlit run app.py
pytest tests/ -v
```

Gebaut mit Streamlit, Plotly und NumPy.

---

Diese Demo ist Teil des Portfolios von [Sebastian Hanisch](https://sebastianhanisch.net) – Operations Research und Machine Learning ([Über mich](https://sebastianhanisch.net/ueber-mich.html)). Mehr zu den Demos: [Interaktive Demos](https://sebastianhanisch.net/demos.html).
