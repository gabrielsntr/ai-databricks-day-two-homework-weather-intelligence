/**
 * Weather Retrieval Console — client behavior.
 *
 * Vanilla JS, no build step, no external requests. Talks to the FastAPI
 * backend defined in routers/weather.py. A few response shapes below
 * (StatsResponse, EmbedResponse, BenchmarkResponse) are not pinned down to
 * exact field names in the frozen spec, so the render helpers accept a
 * handful of plausible aliases and fall back to a raw JSON view rather than
 * breaking silently. Search request/response and RagSummary match the spec
 * exactly (schemas.py section 8, app.py section 9).
 */

(function () {
  "use strict";

  /* ---------------------------------- */
  /* Small utilities                     */
  /* ---------------------------------- */

  function qs(selector, root) {
    return (root || document).querySelector(selector);
  }

  function el(tag, opts, children) {
    var node = document.createElement(tag);
    opts = opts || {};
    if (opts.class) node.className = opts.class;
    if (opts.text != null) node.textContent = opts.text;
    if (opts.html != null) node.innerHTML = opts.html;
    if (opts.attrs) {
      Object.keys(opts.attrs).forEach(function (k) {
        var v = opts.attrs[k];
        if (v !== null && v !== undefined && v !== false) node.setAttribute(k, v);
      });
    }
    (children || []).forEach(function (c) {
      if (c) node.appendChild(c);
    });
    return node;
  }

  function clamp(n, min, max) {
    return Math.min(max, Math.max(min, n));
  }

  function fmtSimilarity(v) {
    if (typeof v !== "number" || Number.isNaN(v)) return "-.---";
    return v.toFixed(3);
  }

  function fmtInt(v) {
    if (typeof v !== "number" || Number.isNaN(v)) return "-";
    return v.toLocaleString("en-US");
  }

  function fmtMs(v) {
    if (typeof v !== "number" || Number.isNaN(v)) return "- ms";
    if (v < 1000) return Math.round(v) + " ms";
    return (v / 1000).toFixed(2) + " s";
  }

  var rtf = typeof Intl !== "undefined" && Intl.RelativeTimeFormat
    ? new Intl.RelativeTimeFormat("en", { numeric: "auto" })
    : null;

  function relativeTime(iso) {
    if (!iso) return null;
    var then = new Date(iso);
    if (Number.isNaN(then.getTime())) return null;
    var diffSec = (then.getTime() - Date.now()) / 1000;
    var abs = Math.abs(diffSec);
    var units = [
      ["year", 31536000],
      ["month", 2592000],
      ["day", 86400],
      ["hour", 3600],
      ["minute", 60],
      ["second", 1],
    ];
    for (var i = 0; i < units.length; i++) {
      var unit = units[i][0];
      var secs = units[i][1];
      if (abs >= secs || unit === "second") {
        var value = Math.round(diffSec / secs);
        if (rtf) return rtf.format(value, unit);
        var suffix = value < 0 ? " ago" : " from now";
        return Math.abs(value) + " " + unit + (Math.abs(value) === 1 ? "" : "s") + suffix;
      }
    }
    return null;
  }

  function pick(obj) {
    // pick(obj, "a", "b", "c") -> first defined, non-null value among aliases
    for (var i = 1; i < arguments.length; i++) {
      var key = arguments[i];
      if (obj && obj[key] !== undefined && obj[key] !== null) return obj[key];
    }
    return undefined;
  }

  /* ---------------------------------- */
  /* Fetch wrapper                       */
  /* ---------------------------------- */

  function api(path, options) {
    options = options || {};
    var init = {
      method: options.method || "GET",
      headers: { Accept: "application/json" },
      signal: options.signal,
    };
    if (options.body !== undefined) {
      init.headers["Content-Type"] = "application/json";
      init.body = JSON.stringify(options.body);
    }
    return fetch(path, init).then(function (res) {
      return res
        .json()
        .catch(function () {
          return null;
        })
        .then(function (data) {
          if (!res.ok) {
            var err = new Error(
              (data && (data.error || data.detail)) || res.statusText || "Request failed"
            );
            err.status = res.status;
            err.body = data;
            throw err;
          }
          return data;
        });
    });
  }

  /* ================================== */
  /* Status pill                         */
  /* ================================== */

  var statusPill = qs("#statusPill");
  var statusText = qs("#statusText");
  var statusStats = qs("#statusStats");
  var statusRefresh = qs("#statusRefresh");
  var statPollHandle = null;

  function setStatusState(state, label) {
    statusPill.setAttribute("data-state", state);
    statusText.textContent = label;
  }

  function loadStats() {
    // StatsResponse (schemas.py): documents, chunks, by_source_type,
    // embedding_coverage, last_synced_at, embedding_model, embedding_dim.
    statusRefresh.setAttribute("data-spinning", "true");
    return api("/weather/stats")
      .then(function (data) {
        data = data || {};
        var documents = data.documents;
        var chunks = data.chunks;
        var coverage = data.embedding_coverage;
        var lastSync = data.last_synced_at;

        qs("#statDocs").textContent = "docs " + fmtInt(documents);
        qs("#statChunks").textContent = "chunks " + fmtInt(chunks);
        qs("#statCoverage").textContent =
          "coverage " + (typeof coverage === "number" ? Math.round(coverage * 100) + "%" : "-");
        var rel = relativeTime(lastSync);
        qs("#statSync").textContent = "synced " + (rel || "never");
        statusStats.hidden = false;

        var label = !documents ? "Index empty" : "Index ready";
        setStatusState("ok", label);
      })
      .catch(function (err) {
        statusStats.hidden = true;
        // 503 is the documented LakebaseUnavailable status; a bare network
        // failure or an unwrapped 5xx from a dead connection pool reads the
        // same to a user, so both are treated as "down". Anything else is
        // an unexpected but non-fatal hiccup.
        var down = err.status === undefined || err.status === 503 || err.status >= 500;
        setStatusState(down ? "down" : "degraded", down ? "Database unreachable" : "Stats unavailable");
      })
      .finally(function () {
        statusRefresh.setAttribute("data-spinning", "false");
      });
  }

  statusRefresh.addEventListener("click", loadStats);

  function startStatsPolling() {
    if (statPollHandle) clearInterval(statPollHandle);
    statPollHandle = setInterval(function () {
      if (document.visibilityState === "visible") loadStats();
    }, 45000);
  }

  document.addEventListener("visibilitychange", function () {
    if (document.visibilityState === "visible") loadStats();
  });

  /* ================================== */
  /* Search                              */
  /* ================================== */

  var searchForm = qs("#searchForm");
  var queryInput = qs("#queryInput");
  var queryField = queryInput.closest(".field");
  var topKInput = qs("#topKInput");
  var sourceTypeGroup = qs("#sourceTypeGroup");
  var explainToggle = qs("#explainToggle");
  var searchSubmit = qs("#searchSubmit");
  var resultsRegion = qs("#resultsRegion");
  var resultsCount = qs("#resultsCount");
  var resultsTiming = qs("#resultsTiming");
  var summaryMount = qs("#summaryMount");

  var currentSourceType = "";
  var currentAbort = null;
  var lastResults = [];

  qs("#topKDown").addEventListener("click", function () {
    topKInput.value = clamp((parseInt(topKInput.value, 10) || 5) - 1, 1, 20);
  });
  qs("#topKUp").addEventListener("click", function () {
    topKInput.value = clamp((parseInt(topKInput.value, 10) || 5) + 1, 1, 20);
  });
  topKInput.addEventListener("change", function () {
    topKInput.value = clamp(parseInt(topKInput.value, 10) || 5, 1, 20);
  });

  sourceTypeGroup.addEventListener("click", function (evt) {
    var btn = evt.target.closest(".segmented__option");
    if (!btn) return;
    currentSourceType = btn.getAttribute("data-value");
    Array.prototype.forEach.call(sourceTypeGroup.querySelectorAll(".segmented__option"), function (b) {
      b.setAttribute("aria-pressed", b === btn ? "true" : "false");
    });
  });

  function severityBadgeClass(sev) {
    if (!sev) return null;
    var v = String(sev).toLowerCase();
    if (["extreme", "severe", "moderate", "minor"].indexOf(v) === -1) return null;
    return "badge--sev-" + v;
  }

  function buildResultCard(result, index) {
    var sourceType = result.source_type || "unknown";
    var badges = [
      el("span", {
        class: "badge badge--source-" + sourceType,
        text: sourceType,
      }),
    ];
    var sevClass = severityBadgeClass(result.severity);
    if (sevClass) {
      badges.push(el("span", { class: "badge badge--sev " + sevClass, text: result.severity }));
    }

    var top = el("div", { class: "result-card__top" }, badges.concat([
      el("span", { class: "result-card__index mono", text: "#" + (index + 1) }),
    ]));

    var similarityValue = typeof result.similarity === "number" ? clamp(result.similarity, 0, 1) : 0;
    var similarity = el("div", { class: "similarity", attrs: { role: "img", "aria-label": "similarity " + fmtSimilarity(similarityValue) } }, [
      el("div", { class: "similarity__meter" }, [
        el("div", { class: "similarity__meter-fill", attrs: { style: "width:" + (similarityValue * 100).toFixed(1) + "%" } }),
      ]),
      el("span", { class: "similarity__value mono", text: fmtSimilarity(similarityValue) }),
    ]);

    var timestamps = el("div", { class: "timestamps" });
    var issuedRel = relativeTime(result.issued_at);
    var expiresRel = relativeTime(result.expires_at);
    if (issuedRel) {
      timestamps.appendChild(
        el("span", {}, [document.createTextNode("issued "), el("time", { class: "mono", text: issuedRel, attrs: { datetime: result.issued_at } })])
      );
    }
    if (expiresRel) {
      timestamps.appendChild(
        el("span", {}, [document.createTextNode("expires "), el("time", { class: "mono", text: expiresRel, attrs: { datetime: result.expires_at } })])
      );
    }
    // NWS reissues near-identical text across zones and successive AFD
    // updates; the API collapses those on (content_hash, chunk_index) and
    // reports what it collapsed rather than hiding it, so surface it here
    // instead of pretending each chunk is a one-off.
    if (typeof result.duplicate_count === "number" && result.duplicate_count > 0) {
      timestamps.appendChild(
        el("span", { class: "result-card__dup-note" }, [
          document.createTextNode(
            "also issued in " +
              result.duplicate_count +
              " other " +
              (result.duplicate_count === 1 ? "document" : "documents")
          ),
        ])
      );
    }

    var raw = el("details", { class: "result-card__raw" }, [
      el("summary", { text: "Raw payload" }),
      el("pre", { class: "mono", text: JSON.stringify(result, null, 2) }),
    ]);

    var headlineText = result.headline || result.event || "Untitled passage";

    var card = el("article", {
      class: "result-card",
      attrs: { id: "result-" + (index + 1), tabindex: "-1" },
    }, [
      top,
      el("div", { class: "result-card__location", text: result.location || "Unknown location" }),
      el("div", { class: "result-card__headline", text: headlineText }),
      el("p", { class: "result-card__chunk", text: result.chunk_text || "" }),
      el("div", { class: "result-card__footer" }, [timestamps, similarity]),
      raw,
    ]);

    return card;
  }

  function renderSkeletons(count) {
    resultsRegion.innerHTML = "";
    var list = el("div", { class: "results-list" });
    for (var i = 0; i < count; i++) {
      list.appendChild(
        el("div", { class: "skeleton-card" }, [
          el("div", { class: "skeleton-line skeleton-line--w40" }),
          el("div", { class: "skeleton-line skeleton-line--w60" }),
          el("div", { class: "skeleton-line skeleton-line--w100" }),
          el("div", { class: "skeleton-line skeleton-line--w80" }),
        ])
      );
    }
    resultsRegion.appendChild(list);
  }

  function renderEmptyResults(query) {
    resultsRegion.innerHTML = "";
    resultsRegion.appendChild(
      el("div", { class: "state-block" }, [
        el("svg", {
          class: "state-block__icon",
          attrs: { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "1.4", "aria-hidden": "true" },
          html: '<circle cx="11" cy="11" r="7" stroke-linecap="round"/><path d="M20 20l-3.5-3.5" stroke-linecap="round"/>',
        }),
        el("p", { class: "state-block__title", text: "No matches" }),
        el("p", {
          class: "state-block__body",
          text: 'Nothing in the index is close enough to "' + query + '". Try a broader query, a different source type, or confirm the index is populated.',
        }),
      ])
    );
  }

  function renderResultsError(message) {
    resultsRegion.innerHTML = "";
    resultsRegion.appendChild(
      el("div", { class: "state-block state-block--error" }, [
        el("svg", {
          class: "state-block__icon",
          attrs: { viewBox: "0 0 24 24", fill: "none", stroke: "currentColor", "stroke-width": "1.4", "aria-hidden": "true" },
          html: '<path d="M12 8v5" stroke-linecap="round"/><circle cx="12" cy="16.2" r="0.9" fill="currentColor" stroke="none"/><path d="M10.3 3.9L2.6 18a1.6 1.6 0 0 0 1.4 2.4h16a1.6 1.6 0 0 0 1.4-2.4L13.7 3.9a1.6 1.6 0 0 0-2.8 0Z"/>',
        }),
        el("p", { class: "state-block__title", text: "Search failed" }),
        el("p", { class: "state-block__body", text: message }),
      ])
    );
  }

  function renderResults(results) {
    resultsRegion.innerHTML = "";
    var list = el("div", { class: "results-list" });
    results.forEach(function (r, i) {
      list.appendChild(buildResultCard(r, i));
    });
    resultsRegion.appendChild(list);
  }

  function statusNote(status, detail) {
    var copy = {
      disabled: "Summary generation is turned off for this deployment.",
      no_results: "No results to summarize.",
      error: "Summary generation failed" + (detail ? ": " + detail : "") + ".",
      refused: "The summarization model declined to answer this query.",
    };
    return copy[status] || "Summary unavailable.";
  }

  function renderSummary(summary) {
    summaryMount.innerHTML = "";
    if (!summary) return;

    if (summary.status !== "ok" || !summary.text) {
      summaryMount.appendChild(
        el("div", { class: "summary-card summary-card--note" + (summary.status === "error" ? " summary-card--error" : "") }, [
          el("div", { class: "summary-card__label", text: "Explanation" }),
          el("p", { class: "summary-card__note", text: statusNote(summary.status, summary.detail) }),
        ])
      );
      return;
    }

    var textEl = el("p", { class: "summary-card__text" });
    var text = summary.text;
    var re = /\[(\d+)\]/g;
    var lastIndex = 0;
    var match;
    while ((match = re.exec(text)) !== null) {
      if (match.index > lastIndex) {
        textEl.appendChild(document.createTextNode(text.slice(lastIndex, match.index)));
      }
      var n = parseInt(match[1], 10);
      if (n >= 1 && n <= lastResults.length) {
        var link = el("a", { text: "[" + n + "]", attrs: { href: "#result-" + n } });
        link.addEventListener("click", function (targetId) {
          return function () {
            var target = document.getElementById(targetId);
            if (target) {
              target.classList.add("result-card--highlight");
              target.focus({ preventScroll: false });
              setTimeout(function () {
                target.classList.remove("result-card--highlight");
              }, 2200);
            }
          };
        }("result-" + n));
        textEl.appendChild(link);
      } else {
        textEl.appendChild(document.createTextNode(match[0]));
      }
      lastIndex = re.lastIndex;
    }
    if (lastIndex < text.length) {
      textEl.appendChild(document.createTextNode(text.slice(lastIndex)));
    }

    summaryMount.appendChild(
      el("div", { class: "summary-card" }, [
        el("div", { class: "summary-card__label", text: "Explanation" + (summary.provider ? " · " + summary.provider : "") }),
        textEl,
      ])
    );
  }

  function runSearch(evt) {
    if (evt) evt.preventDefault();
    var query = queryInput.value.trim();
    if (!query) {
      queryField.setAttribute("data-invalid", "true");
      queryInput.focus();
      return;
    }
    queryField.removeAttribute("data-invalid");

    if (currentAbort) currentAbort.abort();
    currentAbort = new AbortController();

    var topK = clamp(parseInt(topKInput.value, 10) || 5, 1, 20);
    var explain = explainToggle.checked;

    searchSubmit.disabled = true;
    searchSubmit.textContent = "Searching…";
    resultsCount.textContent = "";
    resultsTiming.textContent = "";
    summaryMount.innerHTML = "";
    renderSkeletons(Math.min(topK, 5));

    var body = {
      query: query,
      top_k: topK,
      summarize: explain,
    };
    if (currentSourceType) body.source_type = currentSourceType;

    api("/weather/search", { method: "POST", body: body, signal: currentAbort.signal })
      .then(function (data) {
        lastResults = data.results || [];
        resultsCount.innerHTML = "";
        resultsCount.appendChild(
          el("span", {}, [
            document.createTextNode(lastResults.length === 1 ? "1 result" : lastResults.length + " results"),
          ])
        );
        // NWS reissues identical text across alert zones and successive AFD
        // updates; the API over-fetches, collapses duplicates, and reports
        // the count rather than hiding it. Worth a quiet mention, not a banner.
        if (typeof data.duplicates_collapsed === "number" && data.duplicates_collapsed > 0) {
          resultsCount.appendChild(
            el("span", { class: "results-meta__dup-note" }, [
              document.createTextNode(
                " · " +
                  data.duplicates_collapsed +
                  " duplicate " +
                  (data.duplicates_collapsed === 1 ? "chunk" : "chunks") +
                  " collapsed"
              ),
            ])
          );
        }
        resultsTiming.textContent = typeof data.took_ms === "number" ? fmtMs(data.took_ms) : "";

        if (explain) renderSummary(data.summary);

        if (lastResults.length === 0) {
          renderEmptyResults(query);
        } else {
          renderResults(lastResults);
        }
      })
      .catch(function (err) {
        if (err.name === "AbortError") return;
        lastResults = [];
        var message =
          err.status >= 500
            ? "The database is unreachable right now. Confirm the index is running and try again."
            : err.message || "Something went wrong running that search.";
        renderResultsError(message);
      })
      .finally(function () {
        searchSubmit.disabled = false;
        searchSubmit.textContent = "Search";
      });
  }

  searchForm.addEventListener("submit", runSearch);

  /* ================================== */
  /* Drawers (ingest / benchmark)        */
  /* ================================== */

  function wireDrawer(drawerId, toggleId) {
    var drawer = qs("#" + drawerId);
    var toggle = qs("#" + toggleId);
    toggle.addEventListener("click", function () {
      var open = drawer.getAttribute("data-open") === "true";
      drawer.setAttribute("data-open", open ? "false" : "true");
      toggle.setAttribute("aria-expanded", open ? "false" : "true");
    });
  }
  wireDrawer("ingestDrawer", "ingestToggle");
  wireDrawer("benchmarkDrawer", "benchmarkToggle");

  /* ---------------------------------- */
  /* Ingest                              */
  /* ---------------------------------- */

  var locationInput = qs("#locationInput");
  var locationChips = qs("#locationChips");
  var locations = [];

  function renderChips() {
    locationChips.innerHTML = "";
    locations.forEach(function (loc, i) {
      var chip = el("span", { class: "chip" }, [
        el("span", { text: loc }),
        el("button", { attrs: { type: "button", "aria-label": "Remove " + loc }, text: "×" }),
      ]);
      chip.querySelector("button").addEventListener("click", function () {
        locations.splice(i, 1);
        renderChips();
      });
      locationChips.appendChild(chip);
    });
  }

  locationInput.addEventListener("keydown", function (evt) {
    if (evt.key === "Enter") {
      evt.preventDefault();
      var val = locationInput.value.trim();
      if (val && locations.indexOf(val) === -1) {
        locations.push(val);
        renderChips();
      }
      locationInput.value = "";
    }
  });

  var syncForm = qs("#syncForm");
  var syncSubmit = qs("#syncSubmit");
  var syncResult = qs("#syncResult");
  var syncStats = qs("#syncStats");
  var syncErrors = qs("#syncErrors");
  var embedSubmit = qs("#embedSubmit");
  var lastSyncOk = false;

  function statTile(value, label) {
    return el("div", { class: "stat-tile" }, [
      el("span", { class: "stat-tile__value mono", text: value }),
      el("span", { class: "stat-tile__label", text: label }),
    ]);
  }

  syncForm.addEventListener("submit", function (evt) {
    evt.preventDefault();
    var checked = Array.prototype.slice
      .call(syncForm.querySelectorAll('input[name="source_types"]:checked'))
      .map(function (i) {
        return i.value;
      });
    if (checked.length === 0) {
      renderSyncBanner("error", "Select at least one source type before syncing.");
      return;
    }

    var limit = clamp(parseInt(qs("#limitInput").value, 10) || 50, 1, 200);
    var body = { limit: limit, source_types: checked };
    if (locations.length) body.locations = locations;

    syncSubmit.disabled = true;
    syncSubmit.textContent = "Syncing…";
    syncResult.setAttribute("data-visible", "false");
    embedSubmit.disabled = true;
    lastSyncOk = false;

    api("/weather/sync", { method: "POST", body: body })
      .then(function (data) {
        syncStats.innerHTML = "";
        syncStats.appendChild(statTile(fmtInt(pick(data, "synced")), "synced"));
        syncStats.appendChild(statTile(fmtInt(pick(data, "documents")), "documents"));
        var byType = pick(data, "by_source_type") || {};
        Object.keys(byType).forEach(function (k) {
          syncStats.appendChild(statTile(fmtInt(byType[k]), k));
        });
        syncStats.appendChild(statTile(fmtMs(pick(data, "took_ms")), "duration"));

        var errors = pick(data, "errors") || [];
        syncErrors.innerHTML = "";
        if (errors.length) {
          syncErrors.hidden = false;
          errors.forEach(function (e) {
            syncErrors.appendChild(
              el("li", {}, [
                el("span", { class: "mono", text: (e.location || "unknown") + ": " }),
                document.createTextNode(e.error || "sync failed"),
              ])
            );
          });
        } else {
          syncErrors.hidden = true;
        }

        syncResult.setAttribute("data-visible", "true");
        lastSyncOk = true;
        embedSubmit.disabled = false;
        loadStats();
      })
      .catch(function (err) {
        renderSyncBanner(
          "error",
          err.status >= 500
            ? "The database is unreachable. Confirm it is running and try again."
            : err.message || "Sync failed."
        );
      })
      .finally(function () {
        syncSubmit.disabled = false;
        syncSubmit.textContent = "Sync";
      });
  });

  function renderSyncBanner(kind, message) {
    syncStats.innerHTML = "";
    syncErrors.hidden = true;
    syncResult.setAttribute("data-visible", "true");
    syncResult.querySelectorAll(".banner").forEach(function (b) {
      b.remove();
    });
    syncResult.insertBefore(
      el("div", { class: "banner banner--" + kind, text: message }),
      syncStats
    );
  }

  embedSubmit.addEventListener("click", function () {
    if (!lastSyncOk) return;
    embedSubmit.disabled = true;
    embedSubmit.textContent = "Embedding…";

    api("/weather/embed", { method: "POST", body: {} })
      .then(function (data) {
        syncStats.innerHTML = "";
        syncStats.appendChild(statTile(fmtInt(pick(data, "documents")), "docs embedded"));
        syncStats.appendChild(statTile(fmtInt(pick(data, "chunks")), "chunks written"));
        var deleted = pick(data, "deleted_stale");
        if (deleted !== undefined) syncStats.appendChild(statTile(fmtInt(deleted), "stale purged"));
        var skipped = pick(data, "skipped");
        if (skipped !== undefined) syncStats.appendChild(statTile(fmtInt(skipped), "skipped"));
        syncStats.appendChild(statTile(fmtMs(pick(data, "took_ms")), "duration"));
        syncErrors.hidden = true;
        loadStats();
      })
      .catch(function (err) {
        renderSyncBanner("error", err.message || "Embedding failed.");
      })
      .finally(function () {
        embedSubmit.disabled = false;
        embedSubmit.textContent = "Embed synced documents";
      });
  });

  /* ---------------------------------- */
  /* Benchmark                           */
  /* ---------------------------------- */

  var benchmarkStart = qs("#benchmarkStart");
  var benchmarkConfirm = qs("#benchmarkConfirm");
  var benchmarkResult = qs("#benchmarkResult");
  var runsInput = qs("#runsInput");

  benchmarkStart.addEventListener("click", function () {
    benchmarkConfirm.setAttribute("data-visible", "true");
  });
  qs("#benchmarkConfirmNo").addEventListener("click", function () {
    benchmarkConfirm.setAttribute("data-visible", "false");
  });

  qs("#benchmarkConfirmYes").addEventListener("click", function () {
    benchmarkConfirm.setAttribute("data-visible", "false");
    var runs = clamp(parseInt(runsInput.value, 10) || 5, 1, 50);
    benchmarkResult.innerHTML = "";
    benchmarkResult.appendChild(
      el("div", { class: "skeleton-card", attrs: { style: "margin-top: var(--space-4)" } }, [
        el("div", { class: "skeleton-line skeleton-line--w40" }),
        el("div", { class: "skeleton-line skeleton-line--w100" }),
        el("div", { class: "skeleton-line skeleton-line--w80" }),
      ])
    );
    qs("#benchmarkConfirmYes").disabled = true;
    benchmarkStart.disabled = true;

    api("/weather/benchmark", { method: "POST", body: { confirm: true, runs: runs } })
      .then(renderBenchmark)
      .catch(function (err) {
        benchmarkResult.innerHTML = "";
        if (err.status === 409) {
          benchmarkResult.appendChild(
            el("div", { class: "banner banner--info", attrs: { style: "margin-top: var(--space-4)" } }, [
              el("strong", { text: "Benchmarking is disabled. " }),
              document.createTextNode("This deployment has ENABLE_BENCHMARK turned off."),
            ])
          );
        } else {
          benchmarkResult.appendChild(
            el("div", { class: "banner banner--error", attrs: { style: "margin-top: var(--space-4)" } }, [
              document.createTextNode(err.message || "Benchmark failed to run."),
            ])
          );
        }
      })
      .finally(function () {
        qs("#benchmarkConfirmYes").disabled = false;
        benchmarkStart.disabled = false;
      });
  });

  function renderBenchmark(data) {
    // BenchmarkResponse (schemas.py): exact/indexed are BenchmarkPhaseStats
    // {p50_ms, p95_ms, mean_ms}; speedup, recall_at_k, queries, runs, markdown,
    // took_ms are top-level. recall is one number for the whole run, not a
    // per-phase column: HNSW is approximate, exact scan is the ground truth.
    benchmarkResult.innerHTML = "";
    data = data || {};

    var phases = [];
    if (data.exact) phases.push(Object.assign({ name: "exact" }, data.exact));
    if (data.indexed) phases.push(Object.assign({ name: "indexed (hnsw)" }, data.indexed));

    if (!phases.length) {
      // Unrecognized shape: show it plainly rather than fail silently.
      benchmarkResult.appendChild(
        el("details", { class: "result-card__raw", attrs: { style: "margin-top: var(--space-4)" } }, [
          el("summary", { text: "Benchmark response" }),
          el("pre", { class: "mono", text: JSON.stringify(data, null, 2) }),
        ])
      );
      return;
    }

    var table = el("table", { class: "benchmark-table" }, [
      el("caption", { text: "Latency, exact scan vs. HNSW" }),
    ]);
    var thead = el("thead", {}, [
      el("tr", {}, [
        el("th", { text: "phase" }),
        el("th", { text: "p50" }),
        el("th", { text: "p95" }),
        el("th", { text: "mean" }),
      ]),
    ]);
    var tbody = el("tbody");
    phases.forEach(function (phase) {
      tbody.appendChild(
        el("tr", {}, [
          el("td", { text: phase.name }),
          el("td", { text: fmtMs(phase.p50_ms) }),
          el("td", { text: fmtMs(phase.p95_ms) }),
          el("td", { text: fmtMs(phase.mean_ms) }),
        ])
      );
    });
    table.appendChild(thead);
    table.appendChild(tbody);

    benchmarkResult.appendChild(el("div", { class: "table-scroll" }, [table]));

    var summary = el("div", { class: "benchmark-summary" });
    if (typeof data.speedup === "number") {
      summary.appendChild(statTile(data.speedup.toFixed(2) + "x", "speedup"));
    }
    if (typeof data.recall_at_k === "number") {
      summary.appendChild(statTile(data.recall_at_k.toFixed(3), "recall@k"));
    }
    if (typeof data.queries === "number") {
      summary.appendChild(statTile(fmtInt(data.queries), "queries"));
    }
    if (typeof data.runs === "number") {
      summary.appendChild(statTile(fmtInt(data.runs), "runs each"));
    }
    if (summary.childNodes.length) benchmarkResult.appendChild(summary);

    if (data.markdown) {
      benchmarkResult.appendChild(
        el("details", { class: "result-card__raw", attrs: { style: "margin-top: var(--space-3)" } }, [
          el("summary", { text: "Full report (Markdown)" }),
          el("pre", { class: "mono", text: data.markdown }),
        ])
      );
    }
  }

  /* ================================== */
  /* Init                                */
  /* ================================== */

  loadStats();
  startStatsPolling();
})();
