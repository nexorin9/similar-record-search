/* 相似病历检索系统 · 内嵌页面脚本
 *
 * 职责：
 * 1. 收集当前患者特征表单 → POST /search
 * 2. 渲染 Top-K 命中结果表 + 相似度条形图
 * 3. CSV 导出：GET /search/{query_id}/export?format=csv
 *
 * 明确不写入 HIS：所有 fetch 只读本地 FastAPI 服务，绝不回写任何 HIS 字段。
 */

(function () {
  "use strict";

  // ---- DOM ---------------------------------------------------------------
  var $form = document.getElementById("search-form");
  var $submit = document.getElementById("submit-btn");
  var $reset = document.getElementById("reset-btn");
  var $status = document.getElementById("status");
  var $table = document.getElementById("results-table");
  var $body = document.getElementById("results-body");
  var $empty = document.getElementById("empty-hint");
  var $exportDiv = document.getElementById("export-actions");
  var $export = document.getElementById("export-btn");
  var $exportStatus = document.getElementById("export-status");
  var $err = document.getElementById("error-banner");

  var lastQueryId = null;

  // ---- helpers ----------------------------------------------------------
  function setStatus(text) { $status.textContent = text || ""; }
  function setExportStatus(text) { $exportStatus.textContent = text || ""; }

  function showError(msg) {
    $err.textContent = msg || "未知错误";
    $err.hidden = false;
  }

  function clearError() {
    $err.hidden = true;
    $err.textContent = "";
  }

  function setBusy(busy) {
    $submit.disabled = busy;
    $submit.textContent = busy ? "检索中…" : "检索最相似病历";
  }

  function collectPayload() {
    var labs = {};
    ["wbc","hgb","glu","crea","plt","rbc","lymph_pct","neut_pct"].forEach(function (k) {
      var v = document.getElementById("lab_" + k).value;
      if (v !== "" && !isNaN(parseFloat(v))) {
        labs["lab_" + k] = parseFloat(v);
      }
    });
    var meds = (document.getElementById("medications").value || "")
      .split(/[;,]/).map(function (s) { return s.trim(); }).filter(Boolean);
    return {
      patient_id: document.getElementById("patient_id").value.trim() || null,
      primary_diagnosis: document.getElementById("primary_diagnosis").value.trim(),
      other_diagnoses: document.getElementById("other_diagnoses").value.trim(),
      age: parseInt(document.getElementById("age").value, 10),
      gender: document.getElementById("gender").value,
      discharge_date: document.getElementById("discharge_date").value.trim(),
      labs: labs,
      medications: meds,
      k: parseInt(document.getElementById("k").value, 10) || 10
    };
  }

  function renderResults(resp) {
    $body.innerHTML = "";
    if (!resp || !resp.hits || resp.hits.length === 0) {
      $table.hidden = true;
      $empty.hidden = false;
      $empty.textContent = "无命中结果（可能索引未就绪或库为空）。";
      $exportDiv.hidden = true;
      return;
    }
    $empty.hidden = true;
    $table.hidden = false;
    resp.hits.forEach(function (hit) {
      var tr = document.createElement("tr");

      var rankTd = document.createElement("td");
      rankTd.textContent = hit.rank;
      tr.appendChild(rankTd);

      var pidTd = document.createElement("td");
      pidTd.textContent = hit.patient_id;
      tr.appendChild(pidTd);

      var distTd = document.createElement("td");
      distTd.textContent = (typeof hit.distance === "number")
        ? hit.distance.toFixed(4)
        : String(hit.distance);
      tr.appendChild(distTd);

      var simTd = document.createElement("td");
      var sim = Math.max(0, Math.min(100, hit.similarity_pct || 0));
      var bar = document.createElement("span");
      bar.className = "bar-track";
      var fill = document.createElement("span");
      fill.className = "bar-fill";
      fill.style.width = sim.toFixed(1) + "%";
      bar.appendChild(fill);
      simTd.appendChild(bar);
      simTd.appendChild(document.createTextNode(" " + sim.toFixed(2) + "%"));
      tr.appendChild(simTd);

      $body.appendChild(tr);
    });
    lastQueryId = resp.query_id || resp.queryId || null;
    if (lastQueryId) {
      $exportDiv.hidden = false;
      setExportStatus("");
    } else {
      $exportDiv.hidden = true;
    }
  }

  // ---- 事件 -------------------------------------------------------------
  $form.addEventListener("submit", function (ev) {
    ev.preventDefault();
    clearError();
    var payload = collectPayload();

    // 客户端基础校验（与 Pydantic 字段约束保持一致）
    if (!payload.primary_diagnosis) {
      showError("主要诊断 ICD-10 为必填项");
      return;
    }
    if (isNaN(payload.age) || payload.age < 0 || payload.age > 120) {
      showError("年龄必须在 0–120 之间");
      return;
    }
    if (payload.gender !== "M" && payload.gender !== "F") {
      showError("性别必须为 M 或 F");
      return;
    }
    if (!payload.discharge_date) {
      showError("出院时间不能为空");
      return;
    }

    setBusy(true);
    setStatus("提交 /search 请求…");

    fetch("/search", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload)
    })
      .then(function (resp) {
        if (!resp.ok) {
          return resp.json().then(function (err) {
            throw new Error(
              "HTTP " + resp.status + " · " +
              (err && err.detail ? JSON.stringify(err.detail) : resp.statusText)
            );
          });
        }
        return resp.json();
      })
      .then(function (data) {
        renderResults(data);
        setStatus(
          "命中 " + data.n_results + " 条 · 耗时 " +
          (data.elapsed_ms || 0).toFixed(2) + " ms · " +
          (data.index_n_items || "?") + " 条库内"
        );
      })
      .catch(function (err) {
        showError(err.message || String(err));
        $table.hidden = true;
        $empty.hidden = false;
        $empty.textContent = "本次查询失败，请参见上方错误提示。";
        $exportDiv.hidden = true;
        setStatus("查询失败");
      })
      .finally(function () { setBusy(false); });
  });

  $reset.addEventListener("click", function () {
    $form.reset();
    document.getElementById("age").value = "65";
    document.getElementById("discharge_date").value = "2024-05-12";
    document.getElementById("k").value = "5";
    $body.innerHTML = "";
    $table.hidden = true;
    $empty.hidden = false;
    $empty.textContent = "尚未提交查询；提交后 Top-K 命中结果将在此展示。";
    $exportDiv.hidden = true;
    lastQueryId = null;
    clearError();
    setStatus("");
    setExportStatus("");
  });

  $export.addEventListener("click", function () {
    if (!lastQueryId) {
      setExportStatus("没有可导出的命中（缺 query_id）");
      return;
    }
    setExportStatus("导出中…");
    fetch("/search/" + encodeURIComponent(lastQueryId) + "/export?format=csv", {
      method: "GET"
    })
      .then(function (resp) {
        if (!resp.ok) {
          throw new Error("HTTP " + resp.status);
        }
        return resp.blob();
      })
      .then(function (blob) {
        var url = URL.createObjectURL(blob);
        var a = document.createElement("a");
        a.href = url;
        a.download = "similar_records_" + lastQueryId + ".csv";
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        setExportStatus("已导出 CSV（" + new Date().toLocaleString() + "）");
      })
      .catch(function (err) {
        setExportStatus("导出失败：" + err.message);
      });
  });

  // 首屏轻微初始化：把状态位写一次（便于盲测）
  setStatus("尚未提交查询");
})();
