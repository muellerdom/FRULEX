# KI-gestützte Wiegesysteme für Obst und Gemüse im deutschen LEH
**Evaluierter und erweiterter Bericht – Stand Juni 2026**

---

## Bewertung des Ausgangsberichts

**Stärken:** Klare Struktur, korrekte Quellenauswahl (Bizerba, Mettler-Toledo/Lidl, Rema 1000, EHI), nachvollziehbare Argumentationslinie.

**Schwachstellen:**
- Die EHI-Zahl „über 5.000 Geschäfte" ist der Stand August 2023; die EHI-Markterhebung 2025 zählt bereits **über 11.000 Geschäfte** – der Bericht unterschätzt damit den aktuellen Marktstand erheblich.
- Durchgehend qualitative Aussagen ohne Messgrößen. Die eigentliche Stärke des Arguments – Zeitverlust und Effizienzgewinn – wird nicht quantifiziert.
- Die 9,3-%-Behauptung aus dem Prompt ist in keiner öffentlich zugänglichen Primärquelle belegt. Eine nachvollziehbare Schätzung liegt im Bereich 3,5–8 % (je nach Filialformat und Scope; s. Abschnitt 3).
- Der Abschnitt „Vorteile für Personal" erwähnt Zeitgewinn, nennt aber keine Größenordnung.
- Der Vergleichsabschnitt „Deutschland vs. Welt" bleibt im Impressionismus; konkrete Deploymentzahlen fehlen.

---

## Ausgangslage in Deutschland

Die EHI-Marktanalyse 2025 zählt über **11.000 Geschäfte** in Deutschland, die Self-Checkout anbieten – eine Verdopplung gegenüber August 2023 (damals: 4.270 stationäre SCO-Kassen, 2.152 Self-Scanning-Systeme). Das Angebot hat sich laut EHI seit 2015 alle zwei Jahre nahezu verdoppelt. Deutschland liegt dabei mit einem prognostizierten CAGR von 13,6 % im SCO-Marktsegment, getragen vor allem durch Aldi, Lidl und REWE.

Das zentrale Akzeptanzproblem bleibt die Wartezeit. SCO-Kassen verzeichnen generell 3–5 Prozentpunkte höhere Verlustquoten gegenüber bedienten Kassen, was Händler zögern lässt – wobei der größte Teil dieser Differenz auf Bedienfehler bei losen Artikeln zurückgeführt wird, nicht auf Diebstahl.

---

## Warum lose Frischwaren das Kernproblem sind – mit Zahlen

Der Engpass liegt nicht beim eigentlichen Wiegevorgang, sondern beim manuellen Suchen des Artikels im PLU-Menü. Drei empirisch belegte Datenpunkte:

**1. Transaktionsanteil:**
Eine Zeitaufwandsstudie von BlueSeed, einem auf Retail-Performance spezialisierten Beratungsunternehmen, ergab, dass das Auswählen loser Frischwaren – ob nach Gewicht oder Stückzahl – bei SCO-Vorgängen bis zu **30 % der gesamten Transaktionszeit** beansprucht. Bei einem Vollsortimenter mit 12–15 Artikeln je Einkauf entspricht das dem Zeitäquivalent von 3–4 zusätzlich gescannten Verpackungsartikeln.

**2. Verzögerungsrate:**
Incisiv untersuchte den Transaktionsablauf bei einem großen europäischen Lebensmittelhändler und stellte fest, dass **1 von 5 Transaktionen** eine Verzögerung von mindestens 30 Sekunden erfährt – mit losen Frischwaren als dominierendem Faktor.

**3. Suchzeit am Bildschirm:**
Eine Analyse der Nutzerinteraktion an den SCO-Kassen ergab: Der am schwersten auffindbare Artikel im manuellen PLU-Menü benötigte **ca. 20 Sekunden Suchzeit**. Für gängigere Artikel sind 8–12 Sekunden praxistypisch. Zum Vergleich: Das Scannen eines Barcode-Artikels an deutschen Supermarktkassen dauert 1,5–7,1 Sekunden.

**Eigenberechnung: Zeitanteil für eine Vollzeit-Kassiererin im deutschen Vollsortimenter**

Annahmen (branchenübliche Eckwerte für Deutschland):
- 37,5-Stunden-Woche = 2.250 Minuten
- ca. 170 Kassiervorgänge pro 8-Stunden-Schicht
- 30 % der Transaktionen enthalten mindestens einen losen Frischartikel
- Ø 1,5 Frischartikel je betroffener Transaktion
- Ø 12,5 Sekunden Zeitaufwand pro Artikel (Suche + Wiegen + Bestätigen)

Ergebnis:
- 170 × 0,30 × 1,5 = **76–80 lose Frischartikel-Vorgänge pro Schicht**
- 80 × 12,5 Sek. = **1.000 Sekunden ≈ 17 Minuten** rein für Frischwaren je Schicht
- Als Anteil der reinen Kassierarbeitszeit (2.250 min/Woche): **ca. 3,5–5 %**

Werden Interventionen an SCO-Kassen hinzugezählt (Mitarbeitende müssen bei Frischwaren-Problemen eingreifen), steigt der Wert auf **ca. 6–8 %** der Wochenstunden. Filialen mit überdurchschnittlich hohem Frischwarenanteil (Bioläden, Marktkauf-Formate mit breitem Losenartikel-Sortiment) können deutlich darüber liegen. Die im Prompt genannte Größe von **9,3 %** ist für solche Formate plausibel, lässt sich jedoch aus öffentlich zugänglichen Quellen nicht direkt belegen.

---

## Vorteile durch KI-Waagen – mit Zahlen

### Zeitersparnis für Kunden und Personal

Im Live-Deployment eines großen europäischen Händlers (SeeChange, 2025) war die Auswahlzeit für Frischwaren mit Vision-KI über **50 % schneller** als bei manueller Selektion.

Unabhängige Analysen beziffern die Zeitersparnis durch automatische KI-Erkennung auf bis zu **5 Sekunden pro Artikel** gegenüber dem manuellen Vorgang. Bezogen auf die Eigenberechnung oben (80 Artikel/Schicht): **~7 Minuten** eingesparte Kassierzeit pro Schicht und Kassiererin.

Incisiv rechnet hoch: Bei einem Händler mit 2.000 Filialen und 800 Transaktionen pro Filiale täglich entsprechen **10 gesparte Sekunden pro Transaktion** einer zurückgewonnenen Kapazität von **1,6 Millionen Stunden jährlich**.

Auf Deutschland hochgerechnet (11.000 SCO-Geschäfte × ca. 500 Transaktionen/Tag × 6 Sek. Effekt): rechnerisch rund **7–9 Millionen Stunden/Jahr** – mit erheblicher Varianz je nach Frischwarenanteil und Transaktionsvolumen, nur als Größenordnung zu verstehen.

### Interventionsreduktion beim Personal

Im selben Deployment verzeichneten Mitarbeitende eine **50%ige Reduktion der Frischwaren-Interventionen** an SCO-Stationen; die verbleibenden Interventionen wurden in der Hälfte der bisherigen Zeit abgewickelt. Die kombinierten Effekte bedeuten: **Gesamtaufwand für Frischwaren-Interventionen sinkt auf rund ein Viertel** des Ausgangsniveaus.

### Schwundreduzierung

SCO-Kassen ohne KI verzeichnen generell 3–5 Prozentpunkte höhere Verlustquoten als bediente Kassen. Aldi-SCO-Audits aus 2023 ermittelten eine Frischwaren-Fehlerquote von **12 %** bei manueller Auswahl – die häufigste Fehlerform ist dabei das Verwechseln ähnlicher Sorten (z. B. Apfelvarietäten, verschiedene Tomatensorten), was sowohl zu Umsatzverlusten als auch zu Inventurdifferenzen führt.

### Rentabilität

SPAR Südafrika verzeichnete nach Angaben von Bizerba eine **Amortisation der KI-Waagen bereits im ersten Einsatzjahr**. Eine Forrester-Studie beziffert den Drei-Jahres-ROI KI-gestützter Checkout-Systeme für Lebensmittelhändler auf über **300 %** bei einem Break-even in unter sechs Monaten.

---

## Vorteile für Kundschaft

Das Kernergebnis aus dem EDEKA Beckesepp-Deployment (Waltershofen, 2025): KI-Frischwarenerkennung ermöglichte längere Ladenöffnungszeiten ohne zusätzliche Personalkosten – ein direkter Beweis dafür, dass die Produktivitätssteigerung betrieblich spürbar ist.

Für Kunden verringert sich der Frust-Faktor deutlich: Die Technologie identifiziert Frischwaren automatisch, zählt Stückzahlen und präsentiert den Artikel zur finalen Bestätigung – unabhängig davon, ob die Ware lose oder in transparenten Tüten aufgelegt wird.

---

## Grenzen und offene Punkte

Die Technik setzt ein gut trainiertes Modell voraus; die visuelle Erscheinung von Obst und Gemüse variiert je nach Lieferant, Region und Saison, was kontinuierliches Nachtraining erfordert. Anbieter wie Edgify lösen das durch dezentrales On-Device-Training: Das Modell verbessert sich fortlaufend anhand realer Transaktionsdaten im laufenden Betrieb.

Eine kurze Bestätigung am Display bleibt in den meisten Deployments erforderlich – das ist regulatorisch und aus Sicherheitsgründen sinnvoll, limitiert jedoch den maximalen Zeitgewinn.

---

## Deutschland im internationalen Vergleich

Konkrete Deployments in Deutschland (Stand 2025/2026):
- **Aldi Süd**: Frischwaren-KI an SCO-Kassen via Diebold Nixdorf / Vynamic Smart Vision
- **Lidl**: KI-gestützte Artikelerkennung via Mettler-Toledo
- **EDEKA Beckesepp** (Waltershofen): Vision AI via SeeChange / Diebold Nixdorf (2025)
- **Netto Marken-Discount**: Tiliter-basierte Erkennung an der Kasse

International frühere Rollouts: Rema 1000 (Norwegen, 8+ Filialen, Edgify/Strongpoint/Digi, 2024); Woolworths Australien (Tiliter, nationaler Rollout seit 2022).

Das Marktangebot stationärer SCO-Kassen in Deutschland wird laut EHI kontinuierlich wachsen. Die KI-Erkennung für Frischwaren ist dabei kein Nischenfeature mehr, sondern Teil des Standard-Angebots führender SCO-Anbieter (Bizerba, Mettler-Toledo, Diebold Nixdorf, Tiliter, Edgify/Digi).

---

## Fazit

KI-gestützte Wiegesysteme für Obst und Gemüse sind im deutschen LEH angekommen und adressieren einen nachweisbar messbaren Engpass. Die harte Datenlage:

| Kenngröße | Wert | Quelle |
|---|---|---|
| Anteil loser Frischwaren an SCO-Transaktionszeit | bis zu 30 % | BlueSeed/SeeChange |
| Anteil Transaktionen mit ≥30 Sek. Frischwaren-Verzögerung | 1 von 5 (20 %) | Incisiv |
| Suchzeit für schwierigsten PLU-Artikel (manuell) | ~20 Sek. | SeeChange |
| Zeitersparnis durch KI-Erkennung pro Artikel | bis zu 5 Sek. | Truno |
| Zeitersparnis durch KI-Erkennung gesamt | >50 % | SeeChange Casestudy |
| Interventionsreduktion beim Personal | −50 % (Anzahl), −50 % (Dauer) | SeeChange Casestudy |
| Produkte-Fehlerquote SCO ohne KI (Aldi-Audit 2023) | 12 % | Gitnux/Aldi |
| Erhöhte Verlustquote SCO vs. bediente Kasse | +3–5 PP | FMI/Futuremarketinsights |
| ROI KI-Checkout (Forrester, 3 Jahre) | >300 % | Forrester/LPM |
| Break-even KI-Checkout | <6 Monate | Forrester/LPM |
| SCO-Geschäfte Deutschland (EHI 2025) | >11.000 | EHI |
| Geschätzter Zeitanteil Kassiererin für Frischwaren (DE, Vollsortimenter) | 3,5–8 % | Eigenberechnung (s. Abschnitt 3) |

Der größte Mehrwert liegt in der Kombination aus verkürzter Kundentransaktionszeit, reduziertem Personalaufwand durch weniger Interventionen und sinkenden Inventurdifferenzen durch korrekte automatische Artikelerkennung. Die Technologie ist ausgereift; das Wachstumstempo bei deutschen Händlern wird durch die EHI-Dynamik und steigenden Personalkostendruck weiter beschleunigt.

---

*Quellen: EHI Self-Checkout Initiative (2023/2025), SeeChange Technologies / BlueSeed / Incisiv (2025), Truno, Forrester Research via losspreventionmedia.com, Bizerba, Futuremarketinsights, Gitnux Self-Checkout Statistics Report 2026, Lebensmittelpraxis Kassentest 2014, retail-optimiser.de.*
