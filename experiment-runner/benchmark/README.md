# Local classifier comparison

Run python3 compare.py example.csv --baseline-version v1 --candidate-version v2 > report.json
and python3 -m unittest test_compare.py from this directory. Standard library only.

Use one row per held-out item, consistent binary labels (1 means phishing) and paired predictions. Do not include messages, addresses or names. A blank prediction counts against coverage. F1 uses valid responses only. Manual review time assumes a human reviews every positive and unknown result. The sample is synthetic and provides no evidence of real detection quality.

Before evaluation, freeze the training cutoff and hold out at least one source. Remove duplicated content upstream. Stratification by month and source cannot itself prove the absence of training overlap. Set rejection thresholds for missed items, coverage, false alarms and review burden before seeing results.

## Angebot für IT-Teams

Wir vergleichen zwei Versionen Ihres E-Mail-Klassifikators auf einer lokal verarbeiteten, markierten Stichprobe. Sie erhalten einen Bericht pro Quelle und Zeitraum, einschließlich fehlender Antworten und geschätzter Prüfzeit. Vor dem Test vereinbaren wir Stichprobe, Zeitgrenze, Entscheidungskriterien und Preis für die Wiederholung. Rohdaten verlassen Ihre Umgebung nicht.
