// app.js - Aero-AI Studio Client Logic, Multi-Target Inverse Synthesis & Canvas Visualizer

document.addEventListener('DOMContentLoaded', () => {
  // App State
  const state = {
    mode: 'targets', // 'targets' | 'objective'
    objective: 'max_ld',
    reynolds: 100000,
    alphaMode: 'auto', // 'auto' | 'fixed'
    fixedAlpha: 3.0,
    min_thickness: 0.08,
    max_thickness: 0.16,
    max_camber: 0.10,
    design_name: '',
    activeTab: 'geometryTab',
    activePolar: 'cl',
    currentData: null,
  };

  // DOM Elements - Mode Switcher
  const btnModeTargets = document.getElementById('btnModeTargets');
  const btnModeObjective = document.getElementById('btnModeObjective');
  const panelTargets = document.getElementById('panelTargets');
  const panelObjective = document.getElementById('panelObjective');

  // DOM Elements - Presets
  const presetChips = document.querySelectorAll('.preset-chip');

  // DOM Elements - Target Requirement Cards
  const chkTargetCl = document.getElementById('chkTargetCl');
  const opTargetCl = document.getElementById('opTargetCl');
  const valTargetClInput = document.getElementById('valTargetClInput');
  const valTargetClSlider = document.getElementById('valTargetClSlider');
  const cardTargetCl = document.getElementById('cardTargetCl');
  const bodyTargetCl = document.getElementById('bodyTargetCl');

  const chkTargetCd = document.getElementById('chkTargetCd');
  const opTargetCd = document.getElementById('opTargetCd');
  const valTargetCdInput = document.getElementById('valTargetCdInput');
  const valTargetCdSlider = document.getElementById('valTargetCdSlider');
  const cardTargetCd = document.getElementById('cardTargetCd');
  const bodyTargetCd = document.getElementById('bodyTargetCd');

  const chkTargetLd = document.getElementById('chkTargetLd');
  const opTargetLd = document.getElementById('opTargetLd');
  const valTargetLdInput = document.getElementById('valTargetLdInput');
  const valTargetLdSlider = document.getElementById('valTargetLdSlider');
  const cardTargetLd = document.getElementById('cardTargetLd');
  const bodyTargetLd = document.getElementById('bodyTargetLd');

  const chkTargetCm = document.getElementById('chkTargetCm');
  const opTargetCm = document.getElementById('opTargetCm');
  const valTargetCmInput = document.getElementById('valTargetCmInput');
  const valTargetCmSlider = document.getElementById('valTargetCmSlider');
  const cardTargetCm = document.getElementById('cardTargetCm');
  const bodyTargetCm = document.getElementById('bodyTargetCm');

  // DOM Elements - Objective Mode
  const objectiveBtns = document.querySelectorAll('.obj-btn');
  const targetClGroup = document.getElementById('targetClGroup');
  const targetClSlider = document.getElementById('targetClSlider');
  const targetClInput = document.getElementById('targetClInput');
  const targetClDisplay = document.getElementById('targetClDisplay');

  // DOM Elements - Flight Regime & Alpha
  const reynoldsSlider = document.getElementById('reynoldsSlider');
  const reynoldsInput = document.getElementById('reynoldsInput');
  const reynoldsDisplay = document.getElementById('reynoldsDisplay');
  const chipBtns = document.querySelectorAll('.chip-btn');

  const btnAlphaAuto = document.getElementById('btnAlphaAuto');
  const btnAlphaFixed = document.getElementById('btnAlphaFixed');
  const alphaModeDisplay = document.getElementById('alphaModeDisplay');
  const fixedAlphaBox = document.getElementById('fixedAlphaBox');
  const fixedAlphaSlider = document.getElementById('fixedAlphaSlider');
  const fixedAlphaInput = document.getElementById('fixedAlphaInput');

  // DOM Elements - Geometry Envelope
  const tminInput = document.getElementById('tminInput');
  const tmaxInput = document.getElementById('tmaxInput');
  const tminDisplay = document.getElementById('tminDisplay');
  const tmaxDisplay = document.getElementById('tmaxDisplay');

  const cmaxSlider = document.getElementById('cmaxSlider');
  const cmaxInput = document.getElementById('cmaxInput');
  const cmaxDisplay = document.getElementById('cmaxDisplay');

  const designNameInput = document.getElementById('designNameInput');
  const synthesizeBtn = document.getElementById('synthesizeBtn');
  const btnSpinner = document.getElementById('btnSpinner');
  const btnText = document.getElementById('btnText');

  // DOM Elements - Compliance Banner
  const complianceBanner = document.getElementById('complianceBanner');
  const complianceScoreText = document.getElementById('complianceScoreText');
  const complianceStatusPill = document.getElementById('complianceStatusPill');
  const complianceItemsGrid = document.getElementById('complianceItemsGrid');
  const complianceBadge = document.getElementById('complianceBadge');

  // DOM Elements - KPIs
  const valLd = document.getElementById('valLd');
  const valCl = document.getElementById('valCl');
  const valCd = document.getElementById('valCd');
  const valCm = document.getElementById('valCm');
  const valThick = document.getElementById('valThick');
  const subThick = document.getElementById('subThick');
  const valCamber = document.getElementById('valCamber');
  const subCamber = document.getElementById('subCamber');
  const valAlpha = document.getElementById('valAlpha');

  // DOM Elements - Tabs & Canvases
  const tabBtns = document.querySelectorAll('.tab-btn');
  const tabPanes = document.querySelectorAll('.tab-pane');
  const polarSubtabBtns = document.querySelectorAll('.subtab-btn');

  const airfoilCanvas = document.getElementById('airfoilCanvas');
  const polarCanvas = document.getElementById('polarCanvas');
  const canvasTooltip = document.getElementById('canvasTooltip');

  const chkCamber = document.getElementById('chkCamber');
  const chkThickness = document.getElementById('chkThickness');
  const chkPoints = document.getElementById('chkPoints');
  const btnResetView = document.getElementById('btnResetView');

  const highResPlotImg = document.getElementById('highResPlotImg');
  const plotEmptyState = document.getElementById('plotEmptyState');
  const coordsCodeBlock = document.getElementById('coordsCodeBlock');
  const btnCopyCoords = document.getElementById('btnCopyCoords');
  const reportCodeBlock = document.getElementById('reportCodeBlock');
  const btnCopyReport = document.getElementById('btnCopyReport');

  const btnDownloadDat = document.getElementById('btnDownloadDat');
  const btnDownloadCsv = document.getElementById('btnDownloadCsv');
  const btnDownloadPlot = document.getElementById('btnDownloadPlot');

  const historyList = document.getElementById('historyList');
  const btnRefreshRuns = document.getElementById('btnRefreshRuns');

  // --- 1. Mode Switcher (Target Requirements vs Direct Maximizer) ---
  function setMode(mode) {
    state.mode = mode;
    if (mode === 'targets') {
      btnModeTargets.classList.add('active');
      btnModeObjective.classList.remove('active');
      panelTargets.classList.add('active');
      panelObjective.classList.remove('active');
    } else {
      btnModeTargets.classList.remove('active');
      btnModeObjective.classList.add('active');
      panelTargets.classList.remove('active');
      panelObjective.classList.add('active');
    }
  }

  btnModeTargets.addEventListener('click', () => setMode('targets'));
  btnModeObjective.addEventListener('click', () => setMode('objective'));

  // --- 2. Mission Presets ---
  const PRESET_CONFIGS = {
    long_endurance_uav: {
      cl: { active: true, op: '=', val: 0.85 },
      cd: { active: true, op: '<=', val: 0.0140 },
      ld: { active: true, op: '>=', val: 60 },
      cm: { active: false, op: '>=', val: -0.020 },
      reynolds: 100000,
      tmin: 8.0,
      tmax: 14.0,
      cmax: 8.0,
    },
    heavy_lift_stol: {
      cl: { active: true, op: '>=', val: 1.25 },
      cd: { active: true, op: '<=', val: 0.0220 },
      ld: { active: false, op: '>=', val: 50 },
      cm: { active: false, op: '>=', val: -0.020 },
      reynolds: 120000,
      tmin: 10.0,
      tmax: 18.0,
      cmax: 10.0,
    },
    high_speed_dash: {
      cl: { active: true, op: '=', val: 0.40 },
      cd: { active: true, op: '<=', val: 0.0090 },
      ld: { active: false, op: '>=', val: 40 },
      cm: { active: false, op: '>=', val: -0.020 },
      reynolds: 250000,
      tmin: 6.0,
      tmax: 11.0,
      cmax: 4.0,
    },
    tailless_flying_wing: {
      cl: { active: true, op: '=', val: 0.60 },
      cd: { active: true, op: '<=', val: 0.0130 },
      ld: { active: false, op: '>=', val: 50 },
      cm: { active: true, op: '>=', val: -0.015 },
      reynolds: 150000,
      tmin: 9.0,
      tmax: 13.0,
      cmax: 6.0,
    },
    drone_cruise: {
      cl: { active: true, op: '=', val: 0.50 },
      cd: { active: true, op: '<=', val: 0.0100 },
      ld: { active: false, op: '>=', val: 50 },
      cm: { active: false, op: '>=', val: -0.020 },
      reynolds: 150000,
      tmin: 7.0,
      tmax: 13.0,
      cmax: 6.0,
    },
    extreme_stol: {
      cl: { active: true, op: '>=', val: 1.50 },
      cd: { active: false, op: '<=', val: 0.0250 },
      ld: { active: false, op: '>=', val: 40 },
      cm: { active: false, op: '>=', val: -0.020 },
      reynolds: 100000,
      tmin: 11.0,
      tmax: 18.0,
      cmax: 10.0,
    },
    micro_uav_50k: {
      cl: { active: true, op: '=', val: 0.75 },
      cd: { active: true, op: '<=', val: 0.0200 },
      ld: { active: false, op: '>=', val: 40 },
      cm: { active: false, op: '>=', val: -0.020 },
      reynolds: 50000,
      tmin: 6.0,
      tmax: 12.0,
      cmax: 8.0,
    },
  };

  presetChips.forEach(chip => {
    chip.addEventListener('click', () => {
      presetChips.forEach(c => c.classList.remove('active'));
      chip.classList.add('active');

      const presetKey = chip.dataset.preset;
      if (presetKey === 'custom') return;

      const p = PRESET_CONFIGS[presetKey];
      if (!p) return;

      // Apply Cl
      setCardState(chkTargetCl, cardTargetCl, bodyTargetCl, p.cl.active);
      opTargetCl.value = p.cl.op;
      syncInputSlider(valTargetClInput, valTargetClSlider, p.cl.val, 2);

      // Apply Cd
      setCardState(chkTargetCd, cardTargetCd, bodyTargetCd, p.cd.active);
      opTargetCd.value = p.cd.op;
      syncInputSlider(valTargetCdInput, valTargetCdSlider, p.cd.val, 4);

      // Apply L/D
      setCardState(chkTargetLd, cardTargetLd, bodyTargetLd, p.ld.active);
      opTargetLd.value = p.ld.op;
      syncInputSlider(valTargetLdInput, valTargetLdSlider, p.ld.val, 0);

      // Apply Cm
      setCardState(chkTargetCm, cardTargetCm, bodyTargetCm, p.cm.active);
      opTargetCm.value = p.cm.op;
      syncInputSlider(valTargetCmInput, valTargetCmSlider, p.cm.val, 3);

      // Apply Reynolds
      updateReynolds(p.reynolds);

      // Apply envelope
      tminInput.value = p.tmin.toFixed(1);
      tmaxInput.value = p.tmax.toFixed(1);
      state.min_thickness = p.tmin / 100.0;
      state.max_thickness = p.tmax / 100.0;
      tminDisplay.textContent = p.tmin.toFixed(1);
      tmaxDisplay.textContent = p.tmax.toFixed(1);

      cmaxInput.value = p.cmax.toFixed(1);
      cmaxSlider.value = p.cmax;
      state.max_camber = p.cmax / 100.0;
      cmaxDisplay.textContent = p.cmax.toFixed(1);
    });
  });

  function setCardState(chk, card, body, isActive) {
    chk.checked = isActive;
    if (isActive) {
      card.classList.add('active');
      body.classList.remove('disabled');
    } else {
      card.classList.remove('active');
      body.classList.add('disabled');
    }
  }

  function bindCardToggle(chk, card, body) {
    chk.addEventListener('change', () => {
      setCardState(chk, card, body, chk.checked);
      markCustomPreset();
    });
  }

  bindCardToggle(chkTargetCl, cardTargetCl, bodyTargetCl);
  bindCardToggle(chkTargetCd, cardTargetCd, bodyTargetCd);
  bindCardToggle(chkTargetLd, cardTargetLd, bodyTargetLd);
  bindCardToggle(chkTargetCm, cardTargetCm, bodyTargetCm);

  function syncInputSlider(input, slider, val, decimals = 2) {
    const num = parseFloat(val);
    input.value = num.toFixed(decimals);
    slider.value = num;
  }

  function bindSliderInputPair(input, slider, decimals = 2) {
    slider.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      input.value = v.toFixed(decimals);
      markCustomPreset();
    });
    input.addEventListener('input', (e) => {
      const v = parseFloat(e.target.value);
      if (!isNaN(v)) {
        slider.value = v;
      }
      markCustomPreset();
    });
  }

  bindSliderInputPair(valTargetClInput, valTargetClSlider, 2);
  bindSliderInputPair(valTargetCdInput, valTargetCdSlider, 4);
  bindSliderInputPair(valTargetLdInput, valTargetLdSlider, 0);
  bindSliderInputPair(valTargetCmInput, valTargetCmSlider, 3);

  function markCustomPreset() {
    presetChips.forEach(c => {
      if (c.dataset.preset === 'custom') c.classList.add('active');
      else c.classList.remove('active');
    });
  }

  // --- 3. Direct Objective Grid ---
  objectiveBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      objectiveBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      state.objective = btn.dataset.id;

      if (state.objective === 'target_cl') {
        targetClGroup.classList.remove('hidden');
      } else {
        targetClGroup.classList.add('hidden');
      }
    });
  });

  if (targetClSlider && targetClInput) {
    targetClSlider.addEventListener('input', (e) => {
      const val = parseFloat(e.target.value);
      targetClInput.value = val.toFixed(2);
      targetClDisplay.textContent = val.toFixed(2);
      state.target_cl = val;
    });
    targetClInput.addEventListener('input', (e) => {
      const val = parseFloat(e.target.value) || 0.8;
      targetClSlider.value = val;
      targetClDisplay.textContent = val.toFixed(2);
      state.target_cl = val;
    });
  }

  // --- 4. Reynolds Number Sync ---
  const updateReynolds = (val) => {
    state.reynolds = parseFloat(val);
    reynoldsSlider.value = state.reynolds;
    reynoldsInput.value = state.reynolds;
    reynoldsDisplay.textContent = state.reynolds.toLocaleString();
  };

  reynoldsSlider.addEventListener('input', (e) => updateReynolds(e.target.value));
  reynoldsInput.addEventListener('input', (e) => updateReynolds(e.target.value || 100000));

  chipBtns.forEach(chip => {
    chip.addEventListener('click', () => {
      chipBtns.forEach(c => c.classList.remove('active'));
      chip.classList.add('active');
      updateReynolds(chip.dataset.val);
    });
  });

  // --- 5. Alpha Mode (Auto vs Fixed) ---
  btnAlphaAuto.addEventListener('click', () => {
    state.alphaMode = 'auto';
    btnAlphaAuto.classList.add('active');
    btnAlphaFixed.classList.remove('active');
    alphaModeDisplay.textContent = 'Auto-Optimized';
    fixedAlphaBox.classList.add('hidden');
  });

  btnAlphaFixed.addEventListener('click', () => {
    state.alphaMode = 'fixed';
    btnAlphaFixed.classList.add('active');
    btnAlphaAuto.classList.remove('active');
    alphaModeDisplay.textContent = `Fixed @ ${state.fixedAlpha.toFixed(1)}°`;
    fixedAlphaBox.classList.remove('hidden');
  });

  fixedAlphaSlider.addEventListener('input', (e) => {
    state.fixedAlpha = parseFloat(e.target.value);
    fixedAlphaInput.value = state.fixedAlpha.toFixed(1);
    alphaModeDisplay.textContent = `Fixed @ ${state.fixedAlpha.toFixed(1)}°`;
  });

  fixedAlphaInput.addEventListener('input', (e) => {
    state.fixedAlpha = parseFloat(e.target.value) || 0.0;
    fixedAlphaSlider.value = state.fixedAlpha;
    alphaModeDisplay.textContent = `Fixed @ ${state.fixedAlpha.toFixed(1)}°`;
  });

  // --- 6. Structural Thickness & Camber Sync ---
  tminInput.addEventListener('input', (e) => {
    state.min_thickness = (parseFloat(e.target.value) || 8.0) / 100.0;
    tminDisplay.textContent = (state.min_thickness * 100).toFixed(1);
  });
  tmaxInput.addEventListener('input', (e) => {
    state.max_thickness = (parseFloat(e.target.value) || 16.0) / 100.0;
    tmaxDisplay.textContent = (state.max_thickness * 100).toFixed(1);
  });

  cmaxSlider.addEventListener('input', (e) => {
    state.max_camber = (parseFloat(e.target.value) || 6.0) / 100.0;
    cmaxInput.value = (state.max_camber * 100).toFixed(1);
    cmaxDisplay.textContent = (state.max_camber * 100).toFixed(1);
  });
  cmaxInput.addEventListener('input', (e) => {
    state.max_camber = (parseFloat(e.target.value) || 6.0) / 100.0;
    cmaxSlider.value = (state.max_camber * 100).toFixed(1);
    cmaxDisplay.textContent = (state.max_camber * 100).toFixed(1);
  });

  // --- 7. Tab Navigation ---
  tabBtns.forEach(tab => {
    tab.addEventListener('click', () => {
      tabBtns.forEach(t => t.classList.remove('active'));
      tabPanes.forEach(p => p.classList.remove('active'));

      tab.classList.add('active');
      const paneId = tab.dataset.tab;
      const pane = document.getElementById(paneId);
      if (pane) pane.classList.add('active');
      state.activeTab = paneId;

      if (paneId === 'geometryTab' && state.currentData) {
        drawAirfoil(state.currentData.geometry);
      } else if (paneId === 'polarsTab' && state.currentData) {
        drawPolarChart(state.currentData.polar_sweep, state.currentData.performance);
      }
    });
  });

  polarSubtabBtns.forEach(subtab => {
    subtab.addEventListener('click', () => {
      polarSubtabBtns.forEach(s => s.classList.remove('active'));
      subtab.classList.add('active');
      state.activePolar = subtab.dataset.polar;
      if (state.currentData) {
        drawPolarChart(state.currentData.polar_sweep, state.currentData.performance);
      }
    });
  });

  // Airfoil Canvas Controls
  [chkCamber, chkThickness, chkPoints].forEach(chk => {
    chk.addEventListener('change', () => {
      if (state.currentData) drawAirfoil(state.currentData.geometry);
    });
  });

  btnResetView.addEventListener('click', () => {
    if (state.currentData) drawAirfoil(state.currentData.geometry);
  });

  // Copy Buttons
  btnCopyCoords.addEventListener('click', () => {
    const text = coordsCodeBlock.textContent;
    navigator.clipboard.writeText(text).then(() => {
      btnCopyCoords.textContent = 'Copied!';
      setTimeout(() => { btnCopyCoords.textContent = 'Copy to Clipboard'; }, 2000);
    });
  });

  if (btnCopyReport) {
    btnCopyReport.addEventListener('click', () => {
      const text = reportCodeBlock.textContent;
      navigator.clipboard.writeText(text).then(() => {
        btnCopyReport.textContent = 'Copied!';
        setTimeout(() => { btnCopyReport.textContent = 'Copy Report'; }, 2000);
      });
    });
  }

  // Keyboard Shortcut: Ctrl + Enter
  document.addEventListener('keydown', (e) => {
    if ((e.ctrlKey || e.metaKey) && e.key === 'Enter') {
      e.preventDefault();
      synthesizeBtn.click();
    }
  });

  // --- 8. Airfoil Synthesis Action ---
  synthesizeBtn.addEventListener('click', async () => {
    setLoading(true);
    try {
      let payload = {
        mode: state.mode,
        reynolds: state.reynolds,
        min_thickness: state.min_thickness,
        max_thickness: state.max_thickness,
        min_camber: 0.0,
        max_camber: state.max_camber,
        fixed_alpha: state.alphaMode === 'fixed' ? state.fixedAlpha : null,
        design_name: designNameInput.value.trim() || null,
      };

      if (state.mode === 'targets') {
        const targets = {};
        if (chkTargetCl.checked) {
          targets.cl = {
            value: parseFloat(valTargetClInput.value),
            op: opTargetCl.value,
            weight: 1.0,
          };
        }
        if (chkTargetCd.checked) {
          targets.cd = {
            value: parseFloat(valTargetCdInput.value),
            op: opTargetCd.value,
            weight: 1.0,
          };
        }
        if (chkTargetLd.checked) {
          targets.ld = {
            value: parseFloat(valTargetLdInput.value),
            op: opTargetLd.value,
            weight: 1.0,
          };
        }
        if (chkTargetCm.checked) {
          targets.cm = {
            value: parseFloat(valTargetCmInput.value),
            op: opTargetCm.value,
            weight: 1.0,
          };
        }

        if (Object.keys(targets).length === 0) {
          alert('Please enable at least one aerodynamic target requirement (e.g. Cl).');
          setLoading(false);
          return;
        }

        payload.targets = targets;
      } else {
        payload.objective = state.objective;
        payload.target_cl = state.objective === 'target_cl' ? state.target_cl : null;
      }

      const res = await fetch('/api/optimize', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });

      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || 'Optimization failed');
      }

      const data = await res.json();
      renderResults(data);
      loadPastRuns();
    } catch (err) {
      alert('Error during inverse synthesis: ' + err.message);
    } finally {
      setLoading(false);
    }
  });

  function setLoading(isLoading) {
    if (isLoading) {
      synthesizeBtn.disabled = true;
      btnSpinner.classList.remove('hidden');
      btnText.textContent = 'Synthesizing Airfoil Geometry...';
    } else {
      synthesizeBtn.disabled = false;
      btnSpinner.classList.add('hidden');
      btnText.textContent = '✦ Synthesize Optimal Airfoil';
    }
  }

  // --- 9. Render Results & Verification Banner ---
  function renderResults(data) {
    state.currentData = data;
    const p = data.performance;
    const g = data.geometry;
    const comp = data.compliance;

    // 1. Target Compliance Verification Banner
    if (data.mode === 'targets' && comp && comp.items && comp.items.length > 0) {
      complianceBanner.classList.remove('hidden');
      complianceScoreText.textContent = `${comp.overall_score}% Match`;
      if (comp.overall_score >= 95) {
        complianceBadge.className = 'compliance-badge';
      } else {
        complianceBadge.className = 'compliance-badge partial';
      }

      if (comp.all_satisfied) {
        complianceStatusPill.textContent = 'All Requirements Satisfied';
        complianceStatusPill.style.color = '#166534';
        complianceStatusPill.style.background = '#f0fdf4';
        complianceStatusPill.style.borderColor = '#bbf7d0';
      } else {
        complianceStatusPill.textContent = 'Partial / Physically Feasible';
        complianceStatusPill.style.color = '#c2410c';
        complianceStatusPill.style.background = '#fff7ed';
        complianceStatusPill.style.borderColor = '#fed7aa';
      }

      complianceItemsGrid.innerHTML = '';
      comp.items.forEach(it => {
        const card = document.createElement('div');
        card.className = `compliance-item-card ${it.satisfied ? 'satisfied' : 'unsatisfied'}`;
        const isBetterOrMatched = it.satisfied;
        const deltaFormatted = (it.delta_pct >= 0 ? '+' : '') + it.delta_pct.toFixed(1) + '%';

        card.innerHTML = `
          <div class="comp-item-header">
            <span class="comp-metric-name">${it.label}</span>
            <span class="comp-item-tag ${isBetterOrMatched ? 'matched' : 'effort'}">${isBetterOrMatched ? 'Satisfied' : 'Best Effort'}</span>
          </div>
          <div class="comp-vals-row">
            <span class="comp-target-val">Req: ${it.operator} ${it.target}</span>
            <span class="comp-achieved-val">${it.achieved}</span>
          </div>
          <div class="comp-delta ${it.satisfied ? 'positive' : 'negative'}">
            Error: ${deltaFormatted}
          </div>
        `;
        complianceItemsGrid.appendChild(card);
      });
    } else {
      complianceBanner.classList.add('hidden');
    }

    // 2. KPI Cards
    valLd.textContent = p.ld.toFixed(1);
    valCl.textContent = (p.cl >= 0 ? '+' : '') + p.cl.toFixed(3);
    valCd.textContent = p.cd.toFixed(4);
    valCm.textContent = (p.cm >= 0 ? '+' : '') + p.cm.toFixed(3);
    valThick.textContent = (g.t_max * 100).toFixed(1) + '%';
    subThick.textContent = `at ${(g.x_t * 100).toFixed(1)}% c`;
    valCamber.textContent = (g.c_max * 100).toFixed(1) + '%';
    subCamber.textContent = `at ${(g.x_c * 100).toFixed(1)}% c`;
    valAlpha.textContent = (p.alpha >= 0 ? '+' : '') + p.alpha.toFixed(2) + '°';

    // 2.5 CST Coefficients Panel
    if (g.cst_coefficients && g.cst_coefficients.length === 8) {
      const c = g.cst_coefficients;
      const fmt = (v) => (v >= 0 ? '+' : '') + Number(v).toFixed(4);
      const setCst = (id, val) => {
        const el = document.getElementById(id);
        if (el) el.textContent = fmt(val);
      };
      setCst('cstVal1', c[0]);
      setCst('cstVal2', c[1]);
      setCst('cstVal3', c[2]);
      setCst('cstVal4', c[3]);
      setCst('cstVal5', c[4]);
      setCst('cstVal6', c[5]);
      setCst('cstVal7', c[6]);
      setCst('cstVal8', c[7]);
    }

    // 3. Artifact Download Links
    btnDownloadDat.href = data.artifacts.dat_url;
    btnDownloadCsv.href = data.artifacts.csv_url;
    btnDownloadPlot.href = data.artifacts.plot_url;

    // 4. 5-Panel High-Res Image
    if (data.artifacts.plot_url) {
      highResPlotImg.src = data.artifacts.plot_url + '?t=' + Date.now();
      highResPlotImg.classList.remove('hidden');
      plotEmptyState.classList.add('hidden');
    }

    // 5. Coordinates Text
    const datText = generateSeligDatText(data.summary.design_name, g.coordinates);
    coordsCodeBlock.textContent = datText;

    // 6. Report Text (fetch if available or construct)
    if (data.artifacts.report_url) {
      fetch(data.artifacts.report_url)
        .then(r => r.ok ? r.text() : '')
        .then(txt => { if (txt) reportCodeBlock.textContent = txt; })
        .catch(() => {});
    }

    // 7. Draw Canvas
    if (state.activeTab === 'geometryTab') {
      drawAirfoil(g);
    } else if (state.activeTab === 'polarsTab') {
      drawPolarChart(data.polar_sweep, p);
    }
  }

  function generateSeligDatText(name, coords) {
    let lines = [`${name || 'AI-Synthesized Airfoil'}`];
    coords.forEach(pt => {
      lines.push(`  ${pt[0].toFixed(6)}   ${pt[1].toFixed(6)}`);
    });
    return lines.join('\n');
  }

  // --- 10. 2D Airfoil Canvas Rendering ---
  function drawAirfoil(geometry) {
    if (!geometry || !geometry.coordinates) return;
    const ctx = airfoilCanvas.getContext('2d');
    const width = airfoilCanvas.width;
    const height = airfoilCanvas.height;

    ctx.clearRect(0, 0, width, height);

    const paddingX = 70;
    const paddingY = 60;
    const plotWidth = width - 2 * paddingX;
    const scale = plotWidth;
    const centerY = height / 2 + 10;
    const startX = paddingX;

    const toCanvasX = (x) => startX + x * scale;
    const toCanvasY = (y) => centerY - y * scale;

    // Grid Lines & Axis
    ctx.strokeStyle = 'rgba(120, 113, 108, 0.15)';
    ctx.lineWidth = 1;
    for (let x = 0; x <= 1.0; x += 0.1) {
      const cx = toCanvasX(x);
      ctx.beginPath();
      ctx.moveTo(cx, paddingY);
      ctx.lineTo(cx, height - paddingY);
      ctx.stroke();

      ctx.fillStyle = '#78716c';
      ctx.font = '10px JetBrains Mono';
      ctx.fillText(x.toFixed(1), cx - 8, height - paddingY + 18);
    }

    // Chord Line (y = 0)
    ctx.strokeStyle = 'rgba(120, 113, 108, 0.35)';
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(toCanvasX(0), centerY);
    ctx.lineTo(toCanvasX(1), centerY);
    ctx.stroke();
    ctx.setLineDash([]);

    // 1. Airfoil Surface Path
    const coords = geometry.coordinates;
    ctx.beginPath();
    ctx.moveTo(toCanvasX(coords[0][0]), toCanvasY(coords[0][1]));
    for (let i = 1; i < coords.length; i++) {
      ctx.lineTo(toCanvasX(coords[i][0]), toCanvasY(coords[i][1]));
    }
    ctx.closePath();

    // Gradient Surface Fill (Warm Terracotta/Amber Tint)
    const grad = ctx.createLinearGradient(0, centerY - 60, 0, centerY + 60);
    grad.addColorStop(0, 'rgba(194, 94, 46, 0.18)');
    grad.addColorStop(0.5, 'rgba(194, 94, 46, 0.06)');
    grad.addColorStop(1, 'rgba(180, 83, 9, 0.14)');
    ctx.fillStyle = grad;
    ctx.fill();

    // Surface Outline
    ctx.strokeStyle = '#1c1917';
    ctx.lineWidth = 2.4;
    ctx.stroke();

    // 2. Mean Camber Line (Warm Crimson)
    if (chkCamber.checked && geometry.camber_line) {
      ctx.beginPath();
      ctx.strokeStyle = '#b91c1c';
      ctx.lineWidth = 1.8;
      ctx.setLineDash([5, 4]);
      geometry.camber_line.forEach((pt, i) => {
        const cx = toCanvasX(pt.x);
        const cy = toCanvasY(pt.yc);
        if (i === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 3. Maximum Thickness Caliper Bar
    if (chkThickness.checked) {
      const xt = geometry.x_t;
      const tmax = geometry.t_max;
      const cx = toCanvasX(xt);

      ctx.strokeStyle = '#78716c';
      ctx.lineWidth = 1.4;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      ctx.moveTo(cx, toCanvasY(-tmax * 0.55));
      ctx.lineTo(cx, toCanvasY(tmax * 0.55));
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = '#c25e2e';
      ctx.fillRect(cx - 3, toCanvasY(tmax * 0.5), 6, 2);
      ctx.fillRect(cx - 3, toCanvasY(-tmax * 0.5), 6, 2);

      ctx.fillStyle = '#44403c';
      ctx.font = '600 11px Outfit';
      ctx.fillText(`t/c = ${(tmax * 100).toFixed(1)}%`, cx + 6, toCanvasY(0) - 15);
    }

    // 4. Mesh Boundary Nodes
    if (chkPoints.checked) {
      ctx.fillStyle = '#78716c';
      coords.forEach(pt => {
        ctx.beginPath();
        ctx.arc(toCanvasX(pt[0]), toCanvasY(pt[1]), 2, 0, Math.PI * 2);
        ctx.fill();
      });
    }

    // LE and TE Markers
    ctx.fillStyle = '#c25e2e';
    ctx.beginPath();
    ctx.arc(toCanvasX(0), toCanvasY(0), 4, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = '#57534e';
    ctx.font = '600 10px JetBrains Mono';
    ctx.fillText('LE (0,0)', toCanvasX(0) - 20, toCanvasY(0) - 12);
    ctx.fillText('TE (1,0)', toCanvasX(1) + 6, toCanvasY(0));
  }

  // Interactive Canvas Coordinates Tooltip
  airfoilCanvas.addEventListener('mousemove', (e) => {
    if (!state.currentData) return;
    const rect = airfoilCanvas.getBoundingClientRect();
    const mx = (e.clientX - rect.left) * (airfoilCanvas.width / rect.width);
    const paddingX = 70;
    const scale = airfoilCanvas.width - 2 * paddingX;
    const chordX = (mx - paddingX) / scale;

    if (chordX >= 0 && chordX <= 1.0) {
      canvasTooltip.classList.remove('hidden');
      canvasTooltip.style.left = (e.clientX - rect.left + 15) + 'px';
      canvasTooltip.style.top = (e.clientY - rect.top - 20) + 'px';
      canvasTooltip.innerHTML = `x/c: <strong>${chordX.toFixed(3)}</strong>`;
    } else {
      canvasTooltip.classList.add('hidden');
    }
  });

  airfoilCanvas.addEventListener('mouseleave', () => {
    canvasTooltip.classList.add('hidden');
  });

  // --- 11. Aerodynamic Polars Canvas Rendering with Target Benchmark Overlays ---
  function drawPolarChart(polarSweep, designPoint) {
    if (!polarSweep || polarSweep.length === 0) return;
    const ctx = polarCanvas.getContext('2d');
    const width = polarCanvas.width;
    const height = polarCanvas.height;
    ctx.clearRect(0, 0, width, height);

    const padLeft = 80;
    const padRight = 40;
    const padTop = 30;
    const padBottom = 50;
    const plotW = width - padLeft - padRight;
    const plotH = height - padTop - padBottom;

    let xKey = 'alpha';
    let yKey = state.activePolar;
    let xLabel = 'Angle of Attack α (deg)';
    let yLabel = 'Lift Coefficient Cl';
    let lineColor = '#b91c1c';

    if (state.activePolar === 'cl') {
      yKey = 'cl';
      yLabel = 'Lift Coefficient Cl';
      lineColor = '#b91c1c';
    } else if (state.activePolar === 'cd') {
      yKey = 'cd';
      yLabel = 'Drag Coefficient Cd';
      lineColor = '#29435c';
    } else if (state.activePolar === 'ld') {
      yKey = 'ld';
      yLabel = 'Lift-to-Drag Ratio L/D';
      lineColor = '#15803d';
    } else if (state.activePolar === 'dragPolar') {
      xKey = 'cd';
      yKey = 'cl';
      xLabel = 'Drag Coefficient Cd';
      yLabel = 'Lift Coefficient Cl';
      lineColor = '#7c3aed';
    }

    const xVals = polarSweep.map(p => p[xKey]);
    const yVals = polarSweep.map(p => p[yKey]);

    const minX = Math.min(...xVals);
    const maxX = Math.max(...xVals);
    const minY = Math.min(...yVals);
    const maxY = Math.max(...yVals);

    const marginY = (maxY - minY) * 0.1 || 0.1;
    const domainY = [minY - marginY, maxY + marginY];

    const toX = (v) => padLeft + ((v - minX) / (maxX - minX || 1)) * plotW;
    const toY = (v) => height - padBottom - ((v - domainY[0]) / (domainY[1] - domainY[0] || 1)) * plotH;

    // Grid lines & Axis
    ctx.strokeStyle = 'rgba(120, 113, 108, 0.15)';
    ctx.lineWidth = 1;
    ctx.fillStyle = '#78716c';
    ctx.font = '10px JetBrains Mono';

    const ySteps = 6;
    for (let i = 0; i <= ySteps; i++) {
      const val = domainY[0] + (i / ySteps) * (domainY[1] - domainY[0]);
      const cy = toY(val);
      ctx.beginPath();
      ctx.moveTo(padLeft, cy);
      ctx.lineTo(width - padRight, cy);
      ctx.stroke();
      ctx.fillText(val.toFixed(state.activePolar === 'cd' ? 4 : 2), padLeft - 65, cy + 4);
    }

    // Zero line
    if (domainY[0] <= 0 && domainY[1] >= 0) {
      ctx.strokeStyle = 'rgba(120, 113, 108, 0.4)';
      ctx.beginPath();
      ctx.moveTo(padLeft, toY(0));
      ctx.lineTo(width - padRight, toY(0));
      ctx.stroke();
    }

    // Polar Curve
    ctx.strokeStyle = lineColor;
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    polarSweep.forEach((pt, i) => {
      const cx = toX(pt[xKey]);
      const cy = toY(pt[yKey]);
      if (i === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.stroke();

    // Target Benchmark Line Overlay (When in Target Mode)
    const targets = state.currentData ? (state.currentData.targets || {}) : {};
    if (targets[yKey]) {
      const tVal = targets[yKey].value;
      const tOp = targets[yKey].op;
      if (tVal >= domainY[0] && tVal <= domainY[1]) {
        const ty = toY(tVal);
        ctx.strokeStyle = '#ea580c';
        ctx.lineWidth = 1.8;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        ctx.moveTo(padLeft, ty);
        ctx.lineTo(width - padRight, ty);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.fillStyle = '#ea580c';
        ctx.font = '600 11px Outfit';
        ctx.fillText(`Target: ${tOp} ${tVal.toFixed(yKey === 'cd' ? 4 : 2)}`, width - padRight - 130, ty - 6);
      }
    }

    // Mark Design Operating Point
    if (designPoint) {
      const desX = xKey === 'alpha' ? designPoint.alpha : designPoint.cd;
      const desY = yKey === 'cl' ? designPoint.cl : (yKey === 'cd' ? designPoint.cd : designPoint.ld);

      const cx = toX(desX);
      const cy = toY(desY);

      ctx.fillStyle = '#ffffff';
      ctx.beginPath();
      ctx.arc(cx, cy, 5, 0, Math.PI * 2);
      ctx.fill();

      ctx.strokeStyle = lineColor;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.arc(cx, cy, 8, 0, Math.PI * 2);
      ctx.stroke();

      ctx.fillStyle = '#1c1917';
      ctx.font = '600 11px Outfit';
      ctx.fillText(`Design Point: (${desX.toFixed(2)}, ${desY.toFixed(state.activePolar === 'cd' ? 4 : 2)})`, cx + 12, cy - 8);
    }

    // Target Point Star on Drag Polar (Cl vs Cd)
    if (state.activePolar === 'dragPolar' && targets.cl && targets.cd) {
      const starX = toX(targets.cd.value);
      const starY = toY(targets.cl.value);
      ctx.fillStyle = '#ea580c';
      ctx.font = '16px Outfit';
      ctx.fillText('★ Target Spec', starX + 6, starY - 6);
      ctx.beginPath();
      ctx.arc(starX, starY, 4, 0, Math.PI * 2);
      ctx.fill();
    }

    // Axis Labels
    ctx.fillStyle = '#44403c';
    ctx.font = '600 12px Outfit';
    ctx.fillText(xLabel, width / 2 - 40, height - 12);
  }

  // --- 12. Past Runs Catalog ---
  async function loadPastRuns() {
    try {
      const res = await fetch('/api/runs');
      if (!res.ok) return;
      const runs = await res.json();

      historyList.innerHTML = '';
      if (!runs || runs.length === 0) {
        historyList.innerHTML = '<div class="empty-history">No past runs in outputs/ yet.</div>';
        return;
      }

      runs.forEach(run => {
        const item = document.createElement('div');
        item.className = 'history-item';
        const isTargetMode = run.mode === 'targets';
        const badgeText = isTargetMode ? `TARGET (${run.match_score ? run.match_score + '%' : 'SPEC'})` : run.objective.toUpperCase();

        item.innerHTML = `
          <div class="history-meta">
            <span class="history-name">${run.design_name || run.run_id}</span>
            <span class="history-tag">${badgeText}</span>
            <span class="history-stats">L/D: ${run.ld.toFixed(1)} | Cl: ${run.cl.toFixed(2)} | Re: ${run.reynolds.toLocaleString()}</span>
          </div>
          <div class="history-actions">
            <button class="mini-btn load-run-btn" data-id="${run.run_id}">Load View</button>
            <a href="${run.dat_url}" class="mini-btn" download>⬇ .dat</a>
          </div>
        `;
        historyList.appendChild(item);
      });

      // Bind load buttons
      document.querySelectorAll('.load-run-btn').forEach(btn => {
        btn.addEventListener('click', async () => {
          const runId = btn.dataset.id;
          const r = await fetch(`/api/runs/${runId}`);
          if (r.ok) {
            const d = await r.json();
            renderResults(d);
          }
        });
      });
    } catch (e) {
      console.warn('Could not load past runs', e);
    }
  }

  btnRefreshRuns.addEventListener('click', loadPastRuns);

  // --- 13. Initial Startup ---
  loadPastRuns().then(async () => {
    // If runs exist, load the latest automatically
    const res = await fetch('/api/runs');
    if (res.ok) {
      const runs = await res.json();
      if (runs.length > 0) {
        const latest = await fetch(`/api/runs/${runs[0].run_id}`);
        if (latest.ok) {
          const d = await latest.json();
          renderResults(d);
          return;
        }
      }
    }
    // Otherwise trigger initial run
    synthesizeBtn.click();
  });
});
