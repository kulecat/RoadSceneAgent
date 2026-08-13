const terrainOrder = [
  "multi_lane_straight",
  "freeway_mainline",
  "freeway_ramp",
  "four_way_intersection",
  "t_intersection",
  "curve_road",
  "roundabout",
  "y_intersection_120",
  "y_intersection_asymmetric",
];

function formatMetric(metrics) {
  if (!metrics) return "";
  if (metrics.collision === true) return "collision";
  if (typeof metrics.min_distance === "number") {
    return `d_min ${metrics.min_distance.toFixed(2)} m`;
  }
  if (typeof metrics.event_time === "number") {
    return `t ${metrics.event_time.toFixed(1)} s`;
  }
  return "showcase";
}

function renderVideos(videos, filter = "all") {
  const grid = document.querySelector("#videoGrid");
  const filtered = videos
    .filter((item) => filter === "all" || item.outcome === filter)
    .sort((a, b) => {
      const outcomeCompare = a.outcome.localeCompare(b.outcome);
      if (filter === "all" && outcomeCompare !== 0) return outcomeCompare;
      return terrainOrder.indexOf(a.terrain) - terrainOrder.indexOf(b.terrain);
    });

  grid.innerHTML = filtered
    .map(
      (item) => `
        <article class="video-card" data-outcome="${item.outcome}">
          <video controls muted preload="metadata" poster="${item.poster}">
            <source src="${item.video}" type="video/mp4" />
          </video>
          <div class="video-info">
            <h3>${item.terrain_label}</h3>
            <div class="meta">
              <span class="pill ${item.outcome}">${item.outcome_label}</span>
              <span class="pill">${formatMetric(item.metrics)}</span>
              <span class="pill">${item.duration_s || 10}s</span>
            </div>
          </div>
        </article>
      `
    )
    .join("");
}

function renderMaps(manifest) {
  const container = document.querySelector("#mapGallery");
  const grouped = new Map();
  for (const item of manifest.maps) {
    if (!grouped.has(item.category)) grouped.set(item.category, []);
    grouped.get(item.category).push(item);
  }

  container.innerHTML = terrainOrder
    .filter((category) => grouped.has(category))
    .map((category) => {
      const items = grouped.get(category);
      const label = manifest.category_labels[category] || category;
      return `
        <section class="map-group">
          <h3>${label}</h3>
          <div class="map-grid">
            ${items
              .map(
                (item, index) => `
                  <article class="map-card">
                    <img src="${item.path}" alt="${label} map ${index + 1}" loading="lazy" />
                    <div class="map-info"><h3>${item.title}</h3></div>
                  </article>
                `
              )
              .join("")}
          </div>
        </section>
      `;
    })
    .join("");
}

function main() {
  const manifest = window.ROADSCENEAGENT_SITE_MANIFEST;
  if (!manifest) {
    throw new Error("Missing ROADSCENEAGENT_SITE_MANIFEST");
  }
  renderVideos(manifest.videos, "all");
  renderMaps(manifest);

  document.querySelectorAll("[data-video-filter]").forEach((button) => {
    button.addEventListener("click", () => {
      document.querySelectorAll("[data-video-filter]").forEach((item) => {
        item.classList.toggle("active", item === button);
      });
      renderVideos(manifest.videos, button.dataset.videoFilter);
    });
  });
}

try {
  main();
} catch (error) {
  console.error("Failed to initialize RoadSceneAgent page", error);
}
