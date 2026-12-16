// One-page write-up. Build from the repo root: typst compile --root . writeup/writeup.typ
#set document(title: "Same plant, two photos: how often does a weed classifier change its mind?",
              author: "Matthew Flowerhill", date: datetime(year: 2026, month: 12, day: 16))
#set page(paper: "us-letter", margin: (x: 0.6in, top: 0.5in, bottom: 0.45in))
#set text(font: "Helvetica Neue", size: 9pt, fill: rgb("#191919"), lang: "en")
#set par(leading: 0.5em, spacing: 0.75em)
#show link: set text(fill: rgb("#1a5fb4"))
#let gray(body) = text(fill: rgb("#666666"), body)
#let label(name) = text(weight: "bold", name + ". ")

#text(size: 14pt, weight: "bold")[Same plant, two photos: how often does a weed classifier change its mind?]
#v(-0.35em)
#gray[Matthew Flowerhill · 16 December 2026 · Code, data split and results: #link("https://github.com/mattjunior039/weed-repeatability")[github.com/mattjunior039/weed-repeatability]]

#block(fill: rgb("#f3f6fa"), inset: 8pt, radius: 3pt, width: 100%)[
  #set text(size: 9.6pt)
  *BioCLIP 2 changed its species call on 18.1% of same-day photo pairs of the same plant (95% interval 14.6 to 22.0%). Averaging its scores over flipped and rotated copies of each photo cut that to 13.0% (9.4 to 16.9%), while accuracy rose from 88.0% to 89.9%.*
]

#align(center, image("../results/figure.png", width: 96%,
  alt: "Dot plot of the flip rate with 95% intervals for three models. BioCLIP 2: baseline 18.1%, Fix 1 13.0%, Fix 2 19.9%. DINOv2: baseline 17.7%, Fix 1 14.3%, Fix 2 18.0%. Fine-tuned EfficientNet-B0: baseline 6.5%, Fix 1 5.2%. Below, four pairs of crops of the same plant taken hours apart on one day, each pair given two different species by BioCLIP 2."))

#columns(2, gutter: 0.25in)[
  #label[Question] When the same plant is photographed twice on one day, how often does a weed classifier change its species call, and does a simple fix help? A weeding robot sees each plant many times, and one flip can miss a weed or damage a crop.

  #label[Data] The Moving Fields Weed Dataset (Genze et al. 2024): greenhouse trays photographed from above, most days more than once. Six weeds plus maize and sorghum: 61,329 crops of 2,349 plants on 189 trays, split by tray 70/15/15. The 29 test trays hold 337 plants; 312 of them give 7,634 same-day pairs.

  #label[Method] Frozen BioCLIP 2 (primary) and DINOv2 embeddings, each with a logistic regression, and a fine-tuned EfficientNet-B0. The flip rate is the share of same-day pairs (same plant, same date, different photo) whose predicted species differ; 95% intervals come from 2,000 bootstrap draws over plants or over trays. Fix 1 averages predictions over the 8 flips and rotations of each crop. Fix 2 whitens embeddings by the within-plant covariance of training-tray pairs (WCCN). A background test asks whether soil alone predicts the species. The plan, primary model and primary fix were committed before any model ran; the test trays were scored once.

  #label[Result] Fix 1 lowered every model's flip rate. For BioCLIP 2 it fell 5.1 points (95% interval 2.6 to 8.0 resampling plants, the plan's test, and 1.6 to 7.2 resampling trays; both exclude zero), and accuracy rose from 88.0% to 89.9%. Fix 2 did not reduce flips and cost accuracy. The fine-tuned CNN flipped least: 6.5% (5.2% with Fix 1) at 92.9% accuracy. Flips concentrate in small, young seedlings: 40.8% of pairs flipped in the smallest quarter by box area, 2.5% in the largest. Soil patches alone named the species with 41.4% balanced accuracy (chance 12.5%), so the trays carry species cues a model could learn.

  #label[Limits] One greenhouse and one camera, not field video. POAAN supplies 42% of the pairs from only two test trays, and ALOMY, which flips most, also comes from two. The level depends on the trays (validation trays: 10.4%) and on how pairs are weighted (12.9% to 22.0%, post hoc), but Fix 1 lowered it under every weighting. Flips rise when a plant's two boxes differ in size (post hoc), so some may come from boxing, not the model. The classifiers were not tuned, the CNN was trained once, and some species have few test plants.

  #v(0.2em)
  #gray[#text(size: 7.4pt)[Data: Genze, N., Vahl, W.K., Groth, J. et al. Manually annotated and curated Dataset of diverse Weed Species in Maize and Sorghum for Computer Vision. _Sci Data_ 11, 109 (2024), #link("https://doi.org/10.1038/s41597-024-02945-6")[doi:10.1038/s41597-024-02945-6]. CC BY 4.0; the example photos are cropped and resized.]]
]
