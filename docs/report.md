# teapotter

## Transformacja 3D - neuronowe pola wektorowe

## 1. Cel

Wytrenować trzy niezależne pola wektorowe (flow fields), które deformują
siatki 3D obiektów (bunny, dragon, armadillo) w kształt czajnika (teapot).
Pole musi działać niezależnie od orientacji i skali obiektu wejściowego -
wyjściowy czajnik zawsze wygląda tak samo. Ewaluacja względem siatki
referencyjnej za pomocą IoU, Dice i Chamfer Distance.

## 2. Rozwiązanie

Architektura oparta o MLP ze skip connection i kodowaniem Fouriera
na wejściu.

- Fourier features (L=6) - dla każdej współrzędnej (x, y, z) generowane
  są sin/cos projekcje na 6 częstotliwościach 2^0...2^5. Wejście 3D
  rozszerzone do 39 wymiarów (3 + 3 x 6 x 2). Pozwala sieci uchwycić
  wysokoczęstotliwościowe detale (dzióbek, rączka czajnika).
- DeformationMLP (481k parametrów) - 8 warstw po 256 neuronów z ReLU,
  podzielonych na dwie połowy z skip connection (konkatenacja
  wejścia Fouriera po 4. warstwie: 256 + 39 = 295 -> 256). Warstwa
  wyjściowa Linear(256, 3) zainicjalizowana zerami - sieć startuje
  od transformacji tożsamościowej.
- FlowField - wrapper nad MLP. Dla punktu (x,y,z) i czasu t zwraca
  `p + t * delta(p)`, gdzie delta to wyuczone przesunięcie. Interpolacja
  t in [0, 1] daje płynne przejście między obiektem źródłowym a czajnikiem.

## 3. Dane

Siatki 3D ze Stanford 3D Scanning Repository w formacie OBJ:

- bunny (5.6 MB), dragon (8.5 MB), armadillo (7.9 MB), teapot (210 kB),
  asian_dragon (9.9 MB).
- Preprocessing: decymacja do 20 000 trójkątów (quadric decimation),
  centrowanie w środku masy, normalizacja skali do zakresu [-1, 1].
- Po decymacji: bunny 26k/20k, dragon 26k/20k, armadillo 27k/20k,
  asian_dragon 32k/20k wierzchołków/trójkątów. Teapot 3.2k/6.3k
  (poniżej progu, bez decymacji).
- Próbkowanie: 4096 punktów z powierzchni trójkątów (uniform, ważony
  polem trójkąta) na każdy krok treningowy. Nowe próbkowanie w każdej
  iteracji działa jako augmentacja.

## 4. Trening

- Sprzęt: Apple Silicon, PyTorch MPS backend (MLP na GPU), operacje 3D
  (Chamfer, KNN) na CPU.
- Konfiguracja: 3000 epok, batch 4, Adam(1e-3), cosine annealing LR,
  4096 punktów na próbkę.
- Strata: `L = chamfer_distance + 0.01 x smoothness_loss`.
  - Chamfer Distance: dwukierunkowa średnia kwadratów odległości
    najbliższych sąsiadów (`torch.cdist` + min). Implementacja ręczna
    zamiast PyTorch3D (brak MPS w PyTorch3D).
  - Smoothness: średnia różnica displacementów między punktem a jego
    8 najbliższymi sąsiadami. Waga 0.01 - wyższa (0.1) hamowała
    dopasowanie do detali.
- Augmentacja (na każdym kroku): losowa rotacja Haar-uniform z SO(3)
  (`scipy.spatial.transform.Rotation.random`) + losowe skalowanie
  uniform [0.7, 1.3]. Aplikowana tylko do obiektu źródłowego.
- Czas: ~10 min na model (~5 it/s), 30 min łącznie.

## 5. Wyniki

### Tabela metryk

Dla IoU i Dice wyższe wartości są lepsze; dla Chamfera - niższe.

| Metoda                      |    IoU |   Dice | Chamfer |
| --------------------------- | -----: | -----: | ------: |
| bunny_flow                  | 0.7392 | 0.8500 | 0.00048 |
| dragon_flow                 | 0.6513 | 0.7888 | 0.00070 |
| armadillo_flow              | 0.7975 | 0.8874 | 0.00026 |
| bunny_flow_asian_dragon     | 0.6111 | 0.7586 | 0.00130 |
| dragon_flow_asian_dragon    | 0.6451 | 0.7843 | 0.00024 |
| armadillo_flow_asian_dragon | 0.7548 | 0.8603 | 0.00025 |

### Wizualizacja deformacji (3 kroki pośrednie)

Każdy wiersz pokazuje 5 kroków: obiekt źródłowy (t=0), trzy stany
pośrednie (t=0.25, 0.50, 0.75) i wynikowy czajnik (t=1).

![Bunny -> teapot](../output/deformation_bunny.png)

Bunny - kompaktowy kształt rozkłada się płynnie w korpus czajnika.
Uszy zwijają się w rączkę, przód formuje dzióbek.

![Dragon -> teapot](../output/deformation_dragon.png)

Dragon - rozłożysta geometria (ogon, łapy) wymaga silniejszej deformacji.
Ogon formuje dzióbek, korpus zagęszcza się w bryłę czajnika.

![Armadillo -> teapot](../output/deformation_armadillo.png)

Armadillo - najczytelniejsze przejście. Ręce i nogi składają się
przy t=0.25, w t=0.50 widać owal korpusu, w t=0.75 wyrasta dzióbek
i rączka.

### Niezależność od rotacji obiektu wejściowego

Dla każdego modelu przetestowano 4 rotacje wejścia: oryginalna,
90° wokół X, 45° wokół Y+Z, losowa. Lewa kolumna - wejście
(różne orientacje), prawa - wyjście (t=1).

![Bunny rotation invariance](../output/invariance_bunny.png)

![Dragon rotation invariance](../output/invariance_dragon.png)

![Armadillo rotation invariance](../output/invariance_armadillo.png)

Wyjściowy czajnik zachowuje zbliżoną formę niezależnie od rotacji
obiektu wejściowego. Jest to wynik augmentacji danych - losowych rotacji
Haar-uniform z SO(3) na każdym kroku treningowym.

### Generalizacja na Asian Dragon

![Asian dragon via dragon](../output/deformation_asian_dragon_via_dragon.png)

![Asian dragon via armadillo](../output/deformation_asian_dragon_via_armadillo.png)

![Asian dragon via bunny](../output/deformation_asian_dragon_via_bunny.png)

## 6. Dyskusja

### Porównanie metryk

| Metryka  | Co mierzy                                                | Właściwość                                                   |
| -------- | -------------------------------------------------------- | ------------------------------------------------------------ |
| IoU      | Objętościowe pokrycie dwóch kształtów (voxel grid 64^3)   | Czuły na globalną formę; niewrażliwy na detale powierzchni   |
| Dice     | Harmoniczna średnia precision/recall na voxelach          | Koreluje z IoU; łatwiejszy do interpretacji przy małych IoU   |
| Chamfer  | Średnia odległość najbliższych sąsiadów między point cloudami | Czuły na detale powierzchni; nie wychwytuje brakujących regionów |

### Wnioski z generalizacji na Asian Dragon

Najlepszy wynik dla Asian Dragon uzyskano przez armadillo_flow
(IoU: 0.7548), nie dragon_flow (IoU: 0.6451). To jest nieintuicyjne -
spodziewano się, że pole wytrenowane na smoku najlepiej poradzi sobie
z innym smokiem.

Wyjaśnienie: armadillo_flow ma najniższy Chamfer na danych treningowych
(0.00026), co oznacza że nauczył się najbardziej precyzyjnego mapowania
regionów przestrzeni 3D. Asian Dragon po normalizacji i decymacji ma
zbliżoną skalę i gęstość punktów do armadillo, więc pole transferuje
się dobrze. Dragon_flow ma wyższy Chamfer treningowy (0.00070) -
mniej precyzyjne pole, gorszy transfer.

Metryki generalizacji są porównywalne z treningowymi (w niektórych
przypadkach nawet lepsze), co potwierdza, że augmentacje rotacją/skalą
skutecznie zapobiegły overfittingowi.

## 7. Co nie zadziałało i dlaczego

### 7.1. Convex hull do IoU

Pierwsza wersja ewaluacji tworzyła wypukłą otoczkę (convex hull)
z chmury zdeformowanych punktów i na niej liczyła IoU. Czajnik nie jest
wypukły - ma wklęsłą rączkę, dzióbek, wgłębienie. Convex hull zamieniał
wynik w "blob" i IoU wynosiło ~0.65 niezależnie od jakości deformacji.
Poprawka: próbkowanie punktów z powierzchni meshu + voxelizacja przez
cKDTree (ball query) zamiast winding number na zepsutym meshu.

### 7.2. Winding number na zdeformowanym meshu

Druga próba: deformować wierzchołki meshu (zachowując oryginalne trójkąty)
i używać `mesh.contains()` (winding number) do voxelizacji. Problem:
deformacja wierzchołków bez zmiany topologii tworzy mesh z self-intersections
i odwróconymi normalami. Winding number na takim meshu zwraca śmieci -
IoU spadło do ~0.30. Poprawka: voxelizacja oparta na odległości punktów
(cKDTree nearest neighbor), niezależna od topologii meshu.

### 7.3. Smoothness weight = 0.1

Pierwsza wersja używała wagi 0.1 na smoothness loss. To hamowało sieć -
displacement musiał być "gładki" kosztem dokładności. Best loss osiągał
plateau na ~0.0005. Po zmniejszeniu do 0.01 loss spadł do ~0.0003,
a Chamfer Distance poprawił się o 30-50%.

### 7.4. MLP bez Fourier features

Pierwsza architektura (6 warstw, 331k parametrów, surowe współrzędne xyz)
dawała IoU ~0.66 i rozmyte kontury czajnika. Dodanie Fourier features
(6 częstotliwości, 8 warstw, 481k parametrów) poprawiło IoU do ~0.75
i wyrysowało ostrzejsze detale (dzióbek, rączka).

### 7.5. Point clouds zamiast meshów w wizualizacji

Pierwsze wizualizacje renderowały chmury punktów (kropki). Wynik wyglądał
jak rozproszony szum, nie jak transformacja siatki. PDF wymaga
"wizualizacji siatki" - zamiana na rendering trójkątów z cieniowaniem
(PyVista smooth shading) dała czytelne, profesjonalne obrazki.

## 8. Ograniczenia

- Pola wektorowe są trenowane per-obiekt (jedno pole na parę
  source-target). Nie ma uniwersalnego pola "dowolny obiekt -> czajnik".
  Generalizacja na Asian Dragon działa, ale jest efektem ubocznym, nie
  celem architektury.
- Interpolacja liniowa `p + t x delta` nie gwarantuje dyfeomorfizmu -
  pośrednie kroki mogą mieć self-intersections. Neural ODE dałoby
  gładsze przejścia, ale kosztem wielokrotnie dłuższego treningu.
- Ewaluacja IoU/Dice oparta na point-based voxelization (ball query)
  jest przybliżeniem - nie mierzy prawdziwej objętości bryły, tylko
  gęstość punktów na powierzchni.
- PyTorch3D nie działa na MPS (Apple Silicon) - Chamfer Distance
  zaimplementowany ręcznie przez `torch.cdist`. Dla >10k punktów
  zużywa O(NxM) pamięci.

## 9. Reprodukcja

```bash
# setup
uv sync

# trening wszystkich 3 modeli (3000 epok, ~30 min)
uv run python scripts/train_all.py --epochs 3000

# trening pojedynczego modelu
uv run python scripts/train_all.py --epochs 3000 --mesh-name bunny

# ewaluacja + wizualizacja + rotation invariance
uv run python scripts/evaluate_all.py

# wyniki w output/results/metrics.txt
# wizualizacje w output/*.png
```
