"""Product catalog for the fictional VoltMarkt GmbH.

All brands, products and specs are invented. The catalog is the single source
of truth for both the SQLite `products` table and the Markdown product pages,
so the shop database and the RAG documents can never drift apart.

Product pages are written in German on purpose: the shop is German, and
English emails then have to be answered from German documents (cross-lingual
retrieval is part of what the evaluation measures).
"""

PRODUCTS = [
    {
        "sku": "VM-1001",
        "name": "Voltix PowerCube 65W USB-C Ladegerät (GaN)",
        "slug": "voltix-powercube-65w",
        "category": "Ladegeräte & Kabel",
        "brand": "Voltix",
        "price_eur": 39.99,
        "stock": 184,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "Kompaktes GaN-Netzteil mit zwei USB-C-Anschlüssen und einem USB-A-Anschluss. "
            "Lädt Laptops, Tablets und Smartphones mit bis zu 65 W über USB Power Delivery 3.0. "
            "Etwa 40 % kleiner als klassische Laptop-Netzteile."
        ),
        "specs": {
            "Anschlüsse": "2x USB-C (PD 3.0, PPS), 1x USB-A (QC 3.0)",
            "Max. Leistung": "65 W (ein Port), 45 W + 20 W (zwei Ports)",
            "Eingang": "100–240 V AC, 50/60 Hz",
            "Stecker": "Typ C/F (EU), klappbar",
            "Maße / Gewicht": "52 x 52 x 30 mm / 115 g",
        },
        "in_box": ["Ladegerät", "Kurzanleitung"],
        "compatibility": [
            "Laptops mit USB-C-Ladung bis 65 W",
            "Smartphones und Tablets mit USB-C oder USB-A",
            "Handheld-Spielkonsolen mit USB-C-PD",
        ],
        "faq": [
            ("Ist das Ladegerät mit USB-C kompatibel?",
             "Ja. Es hat zwei USB-C-Anschlüsse mit Power Delivery bis 65 W. Ein USB-C-Kabel ist "
             "nicht im Lieferumfang, passend ist z. B. das Voltix USB-C Kabel 2 m (VM-1003)."),
            ("Kann ich damit meinen Laptop laden?",
             "Ja, wenn der Laptop über USB-C lädt und höchstens 65 W benötigt. Laptops mit "
             "Rundstecker werden nicht unterstützt."),
            ("Ist ein Kabel dabei?", "Nein, ein Kabel ist nicht enthalten."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1002",
        "name": "Voltix Classic 18W USB-A Ladegerät",
        "slug": "voltix-classic-18w",
        "category": "Ladegeräte & Kabel",
        "brand": "Voltix",
        "price_eur": 14.99,
        "stock": 97,
        "warranty_months": 24,
        "usb_c": False,
        "description": (
            "Einfaches Steckernetzteil mit einem USB-A-Anschluss und Quick Charge 3.0. "
            "Ideal für ältere Smartphones, Kopfhörer und Zubehör."
        ),
        "specs": {
            "Anschlüsse": "1x USB-A (Quick Charge 3.0)",
            "Max. Leistung": "18 W",
            "Eingang": "100–240 V AC, 50/60 Hz",
            "Maße / Gewicht": "45 x 38 x 24 mm / 48 g",
        },
        "in_box": ["Ladegerät", "USB-A auf Micro-USB Kabel 1 m"],
        "compatibility": [
            "Geräte mit USB-A-Ladekabel",
            "USB-C-Geräte nur mit USB-A-auf-USB-C-Kabel (ohne Power Delivery, langsamer)",
        ],
        "faq": [
            ("Ist das Ladegerät mit USB-C kompatibel?",
             "Nur eingeschränkt. Das Ladegerät hat keinen USB-C-Anschluss. Mit einem "
             "USB-A-auf-USB-C-Kabel lassen sich USB-C-Geräte laden, aber ohne USB Power Delivery "
             "und mit höchstens 18 W. Laptops können damit nicht geladen werden. Für USB-C "
             "empfehlen wir den Voltix PowerCube 65W (VM-1001)."),
            ("Welches Kabel ist dabei?", "Ein USB-A auf Micro-USB Kabel (1 m)."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1003",
        "name": "Voltix USB-C auf USB-C Kabel 2 m (100 W)",
        "slug": "voltix-usb-c-kabel-2m",
        "category": "Ladegeräte & Kabel",
        "brand": "Voltix",
        "price_eur": 12.99,
        "stock": 412,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "Robustes, nylonummanteltes USB-C-Kabel mit E-Marker-Chip für bis zu 100 W "
            "Ladeleistung. Datenübertragung mit USB 2.0 (480 Mbit/s)."
        ),
        "specs": {
            "Stecker": "USB-C auf USB-C",
            "Länge": "2 m",
            "Max. Leistung": "100 W (20 V / 5 A, E-Marker)",
            "Datenrate": "USB 2.0, 480 Mbit/s",
            "Bildübertragung": "Nein",
        },
        "in_box": ["Kabel", "Klettband"],
        "compatibility": ["Alle Geräte mit USB-C-Anschluss"],
        "faq": [
            ("Kann ich damit einen Monitor anschließen?",
             "Nein, das Kabel überträgt kein Bildsignal. Dafür wird ein USB-C-Kabel mit "
             "DisplayPort Alt Mode benötigt, wie es dem Lumora 27\" 4K Monitor (VM-1008) beiliegt."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1004",
        "name": "Voltix PowerBank 20.000 mAh USB-C PD 30W",
        "slug": "voltix-powerbank-20000",
        "category": "Ladegeräte & Kabel",
        "brand": "Voltix",
        "price_eur": 44.99,
        "stock": 76,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "Powerbank mit 20.000 mAh (74 Wh) für unterwegs. Lädt Smartphones mehrmals voll und "
            "kleinere Laptops mit bis zu 30 W über USB-C Power Delivery."
        ),
        "specs": {
            "Kapazität": "20.000 mAh / 74 Wh",
            "Anschlüsse": "1x USB-C (Ein-/Ausgang, PD 30 W), 2x USB-A (Ausgang, 22,5 W)",
            "Ladezeit der Powerbank": "ca. 3,5 h mit 30-W-Netzteil",
            "Gewicht": "360 g",
        },
        "in_box": ["Powerbank", "USB-C auf USB-C Kabel 0,5 m", "Tragebeutel"],
        "compatibility": ["Smartphones, Tablets, Kopfhörer, kleine Laptops bis 30 W"],
        "faq": [
            ("Darf ich die Powerbank im Flugzeug mitnehmen?",
             "Ja, mit 74 Wh liegt sie unter der üblichen Grenze von 100 Wh. Sie muss im "
             "Handgepäck transportiert werden, nicht im aufgegebenen Koffer."),
            ("Kann ich die Powerbank und ein Gerät gleichzeitig laden?",
             "Ja, Pass-Through-Laden wird unterstützt."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1005",
        "name": "Nordklang Aria ANC Over-Ear Kopfhörer",
        "slug": "nordklang-aria-anc",
        "category": "Audio",
        "brand": "Nordklang",
        "price_eur": 149.00,
        "stock": 58,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "Kabellose Over-Ear-Kopfhörer mit aktiver Geräuschunterdrückung (ANC), "
            "Transparenzmodus und bis zu 40 Stunden Akkulaufzeit."
        ),
        "specs": {
            "Verbindung": "Bluetooth 5.3, Multipoint (2 Geräte), 3,5-mm-Klinke",
            "Codecs": "SBC, AAC",
            "Akkulaufzeit": "bis 40 h (ANC aus), bis 30 h (ANC an)",
            "Laden": "USB-C, 10 Min. Laden = 5 h Wiedergabe",
            "Gewicht": "254 g",
        },
        "in_box": ["Kopfhörer", "USB-C Ladekabel", "3,5-mm-Audiokabel", "Transporttasche"],
        "compatibility": ["Alle Bluetooth-Geräte", "Kabelbetrieb über 3,5-mm-Klinke auch bei leerem Akku"],
        "faq": [
            ("Funktioniert der Kopfhörer mit Kabel, wenn der Akku leer ist?",
             "Ja, über das mitgelieferte 3,5-mm-Kabel (ohne ANC)."),
            ("Wie setze ich den Kopfhörer zurück?",
             "Power- und ANC-Taste gleichzeitig 10 Sekunden gedrückt halten, bis die LED "
             "dreimal violett blinkt."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1006",
        "name": "Nordklang Pebble True Wireless In-Ear",
        "slug": "nordklang-pebble-in-ear",
        "category": "Audio",
        "brand": "Nordklang",
        "price_eur": 79.99,
        "stock": 133,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "Kleine True-Wireless-Ohrhörer mit Ladecase, Spritzwasserschutz nach IPX4 und "
            "bis zu 28 Stunden Gesamtlaufzeit mit Case."
        ),
        "specs": {
            "Verbindung": "Bluetooth 5.3",
            "Akkulaufzeit": "7 h (Ohrhörer), 28 h (mit Case)",
            "Laden": "USB-C und Qi-kabellos",
            "Schutzklasse": "IPX4",
        },
        "in_box": ["Ohrhörer", "Ladecase", "Silikonaufsätze S/M/L", "USB-C Kabel"],
        "compatibility": ["Alle Bluetooth-Geräte"],
        "faq": [
            ("Kann ich die Ohrhörer zurückgeben?",
             "Ja, solange die Hygieneversiegelung unbeschädigt ist. Nach Entfernen der "
             "Versiegelung ist eine Rückgabe aus Hygienegründen ausgeschlossen. Ihre "
             "Gewährleistungsrechte bei Defekten bleiben unberührt."),
            ("Kann ich nur einen Ohrhörer benutzen?", "Ja, beide Seiten funktionieren auch einzeln."),
        ],
        "return_exception": "Rückgabe nur mit unbeschädigter Hygieneversiegelung.",
    },
    {
        "sku": "VM-1007",
        "name": "Nordklang Boom Mini Bluetooth-Lautsprecher",
        "slug": "nordklang-boom-mini",
        "category": "Audio",
        "brand": "Nordklang",
        "price_eur": 59.99,
        "stock": 64,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "Wasserdichter Bluetooth-Lautsprecher (IP67) mit 12 Stunden Akkulaufzeit und "
            "Karabinerschlaufe. Zwei Lautsprecher lassen sich zu Stereo koppeln."
        ),
        "specs": {
            "Leistung": "10 W",
            "Akkulaufzeit": "bis 12 h",
            "Laden": "USB-C",
            "Schutzklasse": "IP67 (staub- und wasserdicht)",
        },
        "in_box": ["Lautsprecher", "USB-C Kabel"],
        "compatibility": ["Alle Bluetooth-Geräte"],
        "faq": [
            ("Kann der Lautsprecher schwimmen?",
             "Nein. Er ist bis 1 m Tiefe für 30 Minuten wasserdicht, schwimmt aber nicht."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1008",
        "name": "Lumora 27\" 4K Monitor USB-C (65 W)",
        "slug": "lumora-27-4k-usb-c",
        "category": "Monitore",
        "brand": "Lumora",
        "price_eur": 349.00,
        "stock": 22,
        "warranty_months": 36,
        "usb_c": True,
        "description": (
            "27-Zoll-IPS-Monitor mit 4K-Auflösung. Ein einziges USB-C-Kabel überträgt Bild, Daten "
            "und lädt das Notebook mit bis zu 65 W."
        ),
        "specs": {
            "Auflösung": "3840 x 2160, 60 Hz",
            "Panel": "IPS, 99 % sRGB",
            "Anschlüsse": "1x USB-C (DP Alt Mode, PD 65 W), 2x HDMI 2.0, 1x DisplayPort 1.4, 2x USB-A Hub",
            "Ergonomie": "höhenverstellbar, Pivot, VESA 100",
        },
        "in_box": ["Monitor", "Standfuß", "USB-C Kabel 1,5 m", "HDMI-Kabel", "Netzkabel"],
        "compatibility": [
            "Notebooks mit USB-C DisplayPort Alt Mode oder Thunderbolt",
            "Spielkonsolen und PCs über HDMI/DisplayPort",
        ],
        "faq": [
            ("Lädt der Monitor mein Notebook?",
             "Ja, über USB-C mit bis zu 65 W, sofern das Notebook Laden über USB-C unterstützt."),
            ("Was ist bei Pixelfehlern?",
             "Lumora garantiert Pixelfehlerklasse I gemäß ISO 9241-307. Melden Sie Pixelfehler "
             "innerhalb der Garantie über unseren Kundenservice."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1009",
        "name": "Lumora 24\" Full-HD Monitor",
        "slug": "lumora-24-full-hd",
        "category": "Monitore",
        "brand": "Lumora",
        "price_eur": 129.00,
        "stock": 47,
        "warranty_months": 36,
        "usb_c": False,
        "description": "24-Zoll-Büromonitor mit Full-HD-Auflösung, 75 Hz und Blaulichtfilter.",
        "specs": {
            "Auflösung": "1920 x 1080, 75 Hz",
            "Panel": "IPS",
            "Anschlüsse": "1x HDMI 1.4, 1x DisplayPort 1.2, 1x VGA",
            "Ergonomie": "neigbar, VESA 75",
        },
        "in_box": ["Monitor", "Standfuß", "HDMI-Kabel", "Netzkabel"],
        "compatibility": ["PCs und Notebooks mit HDMI, DisplayPort oder VGA"],
        "faq": [
            ("Hat der Monitor einen USB-C-Anschluss?",
             "Nein. Notebooks mit USB-C lassen sich über einen Adapter oder Hub mit HDMI-Ausgang "
             "anschließen, z. B. den Spreetech USB-C Hub 7-in-1 (VM-1013)."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1010",
        "name": "Kaltberg Fit 2 Smartwatch",
        "slug": "kaltberg-fit-2",
        "category": "Wearables",
        "brand": "Kaltberg",
        "price_eur": 129.99,
        "stock": 39,
        "warranty_months": 24,
        "usb_c": False,
        "description": (
            "Smartwatch mit AMOLED-Display, GPS, Herzfrequenz- und Schlafmessung und bis zu "
            "10 Tagen Akkulaufzeit."
        ),
        "specs": {
            "Display": "1,4\" AMOLED",
            "Sensoren": "GPS, Herzfrequenz, SpO2, Beschleunigung",
            "Akkulaufzeit": "bis 10 Tage",
            "Laden": "magnetisches Ladekabel mit USB-A-Stecker",
            "Wasserdicht": "5 ATM",
        },
        "in_box": ["Smartwatch", "Magnetisches Ladekabel (USB-A)"],
        "compatibility": ["Android ab Version 10", "iOS ab Version 15"],
        "faq": [
            ("Kann ich die Uhr mit einem USB-C-Ladegerät laden?",
             "Das Ladekabel hat einen USB-A-Stecker. Für USB-C-Ladegeräte benötigen Sie einen "
             "USB-A-auf-USB-C-Adapter."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1011",
        "name": "Pixelhaus Tab 11 Tablet 128 GB",
        "slug": "pixelhaus-tab-11",
        "category": "Tablets & Smartphones",
        "brand": "Pixelhaus",
        "price_eur": 299.00,
        "stock": 31,
        "warranty_months": 24,
        "usb_c": True,
        "description": "11-Zoll-Android-Tablet mit 2K-Display, 128 GB Speicher und Stifteingabe.",
        "specs": {
            "Display": "11\" IPS, 2000 x 1200, 90 Hz",
            "Speicher": "6 GB RAM, 128 GB (erweiterbar per microSD bis 1 TB)",
            "Akku": "8.000 mAh, Laden über USB-C mit 18 W",
            "Betriebssystem": "Android 15",
        },
        "in_box": ["Tablet", "USB-C Kabel", "Netzteil 18 W"],
        "compatibility": ["Pixelhaus Pen (separat erhältlich)", "microSD-Karten bis 1 TB"],
        "faq": [
            ("Kann ich das Tablet mit einem 65-W-Ladegerät laden?",
             "Ja, das Tablet nimmt sich nur die Leistung, die es braucht (max. 18 W)."),
        ],
        "return_exception": "Rückgabe nur nach Zurücksetzen auf Werkseinstellungen und Abmelden aller Konten.",
    },
    {
        "sku": "VM-1012",
        "name": "Pixelhaus Phone S5 256 GB",
        "slug": "pixelhaus-phone-s5",
        "category": "Tablets & Smartphones",
        "brand": "Pixelhaus",
        "price_eur": 449.00,
        "stock": 18,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "6,4-Zoll-Smartphone mit OLED-Display, 50-MP-Kamera, 5G und 256 GB Speicher. "
            "Hinweis: Im Lieferumfang ist kein Netzteil enthalten."
        ),
        "specs": {
            "Display": "6,4\" OLED, 120 Hz",
            "Speicher": "8 GB RAM, 256 GB",
            "Kamera": "50 MP Haupt, 12 MP Ultraweitwinkel, 10 MP Front",
            "Akku": "4.600 mAh, USB-C PD bis 33 W, Qi 15 W",
            "SIM": "Nano-SIM + eSIM, 5G",
        },
        "in_box": ["Smartphone", "USB-C auf USB-C Kabel", "SIM-Werkzeug"],
        "compatibility": ["USB-C-PD-Ladegeräte, z. B. Voltix PowerCube 65W (VM-1001)"],
        "faq": [
            ("Ist ein Ladegerät dabei?",
             "Nein, nur ein USB-C-Kabel. Empfohlen wird ein USB-C-PD-Ladegerät ab 30 W."),
            ("Hat das Handy einen Kopfhöreranschluss?", "Nein, Audio läuft über USB-C oder Bluetooth."),
        ],
        "return_exception": "Rückgabe nur nach Zurücksetzen auf Werkseinstellungen und Abmelden aller Konten.",
    },
    {
        "sku": "VM-1013",
        "name": "Spreetech USB-C Hub 7-in-1",
        "slug": "spreetech-usb-c-hub-7in1",
        "category": "PC-Zubehör",
        "brand": "Spreetech",
        "price_eur": 49.99,
        "stock": 120,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "Aluminium-Hub für Notebooks mit USB-C: erweitert um HDMI, USB-A, SD-Kartenleser und "
            "USB-C-Ladeeingang."
        ),
        "specs": {
            "Anschlüsse": "1x HDMI (4K 30 Hz), 2x USB-A 3.0, 1x USB-C PD-Eingang (bis 100 W), SD, microSD, 1x USB-C Daten",
            "Kabel": "fest, 15 cm",
        },
        "in_box": ["Hub"],
        "compatibility": [
            "Notebooks und Tablets mit USB-C und DisplayPort Alt Mode (für HDMI)",
            "Ohne DP Alt Mode funktionieren nur USB und Kartenleser",
        ],
        "faq": [
            ("Funktioniert HDMI an jedem USB-C-Anschluss?",
             "Nein. Der USB-C-Anschluss des Notebooks muss DisplayPort Alt Mode unterstützen."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1014",
        "name": "Spreetech K87 Mechanische Tastatur (QWERTZ)",
        "slug": "spreetech-k87-tastatur",
        "category": "PC-Zubehör",
        "brand": "Spreetech",
        "price_eur": 89.99,
        "stock": 44,
        "warranty_months": 24,
        "usb_c": True,
        "description": (
            "Tenkeyless-Tastatur mit deutschem QWERTZ-Layout, taktilen Schaltern, "
            "Hot-Swap-Sockeln und weißer Beleuchtung."
        ),
        "specs": {
            "Layout": "Deutsch (QWERTZ), 87 Tasten",
            "Schalter": "taktil, Hot-Swap (3-Pin und 5-Pin)",
            "Verbindung": "abnehmbares USB-C-Kabel (USB-C auf USB-A, 1,8 m)",
        },
        "in_box": ["Tastatur", "USB-C auf USB-A Kabel", "Keycap-Puller"],
        "compatibility": ["Windows, macOS, Linux"],
        "faq": [
            ("Gibt es die Tastatur mit US-Layout?", "Nein, nur mit deutschem QWERTZ-Layout."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1015",
        "name": "Spreetech M3 Kabellose Maus",
        "slug": "spreetech-m3-maus",
        "category": "PC-Zubehör",
        "brand": "Spreetech",
        "price_eur": 29.99,
        "stock": 210,
        "warranty_months": 24,
        "usb_c": True,
        "description": "Leise, wiederaufladbare Maus mit Bluetooth und 2,4-GHz-Empfänger.",
        "specs": {
            "Verbindung": "Bluetooth 5.0 und 2,4 GHz (USB-A-Empfänger)",
            "Sensor": "bis 4.000 DPI",
            "Akku": "bis 70 Tage, Laden über USB-C",
        },
        "in_box": ["Maus", "USB-A-Empfänger", "USB-C Ladekabel"],
        "compatibility": ["Windows, macOS, ChromeOS, Android", "Für Geräte ohne USB-A: Bluetooth nutzen"],
        "faq": [
            ("Mein Notebook hat nur USB-C. Funktioniert die Maus?",
             "Ja, über Bluetooth. Der Empfänger hat einen USB-A-Stecker und braucht sonst einen Adapter."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1016",
        "name": "Brennwerk Stream 1080p Webcam",
        "slug": "brennwerk-stream-1080p",
        "category": "PC-Zubehör",
        "brand": "Brennwerk",
        "price_eur": 59.99,
        "stock": 53,
        "warranty_months": 24,
        "usb_c": False,
        "description": "Full-HD-Webcam mit Autofokus, Stereo-Mikrofon und Sichtschutzklappe.",
        "specs": {
            "Auflösung": "1920 x 1080 bei 30 fps",
            "Mikrofon": "Stereo, Rauschunterdrückung",
            "Anschluss": "festes USB-A-Kabel, 1,5 m",
        },
        "in_box": ["Webcam mit Halteclip"],
        "compatibility": ["Windows, macOS, Linux (UVC, ohne Treiber)"],
        "faq": [
            ("Brauche ich einen Treiber?", "Nein, die Kamera ist UVC-kompatibel und funktioniert per Plug & Play."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1017",
        "name": "Tessin Rapid Externe SSD 1 TB USB-C",
        "slug": "tessin-rapid-ssd-1tb",
        "category": "Speicher",
        "brand": "Tessin",
        "price_eur": 109.00,
        "stock": 67,
        "warranty_months": 60,
        "usb_c": True,
        "description": "Stoßfeste externe SSD mit bis zu 1.050 MB/s über USB 3.2 Gen 2.",
        "specs": {
            "Kapazität": "1 TB",
            "Geschwindigkeit": "bis 1.050 MB/s lesen, 1.000 MB/s schreiben",
            "Anschluss": "USB-C (USB 3.2 Gen 2)",
            "Format ab Werk": "exFAT",
        },
        "in_box": ["SSD", "USB-C auf USB-C Kabel", "USB-C auf USB-A Kabel"],
        "compatibility": ["Windows, macOS, Linux, Spielkonsolen (für Spiele-Archiv)"],
        "faq": [
            ("Gilt die Garantie auch für verlorene Daten?",
             "Nein. Die 5-Jahres-Herstellergarantie deckt die Hardware ab, keine Datenrettung."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1018",
        "name": "Tessin microSDXC 128 GB",
        "slug": "tessin-microsd-128gb",
        "category": "Speicher",
        "brand": "Tessin",
        "price_eur": 19.99,
        "stock": 350,
        "warranty_months": 60,
        "usb_c": False,
        "description": "microSDXC-Speicherkarte (A2, V30) für Smartphones, Tablets und Action-Cams.",
        "specs": {
            "Kapazität": "128 GB",
            "Klasse": "UHS-I, U3, V30, A2",
            "Geschwindigkeit": "bis 160 MB/s lesen, 90 MB/s schreiben",
        },
        "in_box": ["microSD-Karte", "SD-Adapter"],
        "compatibility": ["Geräte mit microSDXC-Unterstützung, z. B. Pixelhaus Tab 11 (VM-1011)"],
        "faq": [],
        "return_exception": None,
    },
    {
        "sku": "VM-1019",
        "name": "Lumora Smart LED Lampe E27, 3er-Set",
        "slug": "lumora-smart-led-e27",
        "category": "Smart Home",
        "brand": "Lumora",
        "price_eur": 34.99,
        "stock": 88,
        "warranty_months": 24,
        "usb_c": False,
        "description": "Dimmbare WLAN-LED-Lampen mit 16 Mio. Farben, steuerbar per App und Sprachassistent.",
        "specs": {
            "Sockel": "E27",
            "Leistung": "9 W (entspricht 60 W)",
            "Verbindung": "WLAN 2,4 GHz (kein 5 GHz)",
            "Energieeffizienzklasse": "F",
        },
        "in_box": ["3 Lampen"],
        "compatibility": ["WLAN mit 2,4 GHz", "Lumora-App für Android und iOS"],
        "faq": [
            ("Die Lampe verbindet sich nicht mit meinem WLAN.",
             "Die Lampen unterstützen nur 2,4 GHz. Aktivieren Sie im Router ein 2,4-GHz-Netz."),
        ],
        "return_exception": None,
    },
    {
        "sku": "VM-1020",
        "name": "Kaltberg Lumen 6\" E-Book-Reader",
        "slug": "kaltberg-lumen-ereader",
        "category": "Tablets & Smartphones",
        "brand": "Kaltberg",
        "price_eur": 119.00,
        "stock": 26,
        "warranty_months": 24,
        "usb_c": True,
        "description": "6-Zoll-E-Book-Reader mit E-Ink-Display, Frontlicht und 16 GB Speicher.",
        "specs": {
            "Display": "6\" E-Ink, 300 ppi, warmes Frontlicht",
            "Speicher": "16 GB",
            "Formate": "EPUB, PDF, TXT, MOBI",
            "Laden": "USB-C",
            "Wasserdicht": "IPX8",
        },
        "in_box": ["E-Book-Reader", "USB-C Kabel"],
        "compatibility": ["E-Books ohne Kopierschutz oder mit Adobe DRM"],
        "faq": [],
        "return_exception": None,
    },
]
