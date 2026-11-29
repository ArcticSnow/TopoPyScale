/*
 * Config builder of TopoPyScale: a form generated from the keys of config.yml (data.js, written by
 * doc/make_config_builder.py from the code), which checks the values as they are typed, shows what the target
 * variables take, and writes a short config.yml (the keys that differ from their defaults).
 *
 * The core (no page) also runs under node: tests/test_config_builder.py compares its dependency table, checks and
 * config.yml with those of the Python code.
 */
(function (root) {
  'use strict';

  // =============================================================================================== core
  function core(DATA) {
    const KEYS = DATA.keys;
    const BY = {};
    KEYS.forEach(function (k) { BY[k.key] = k; });
    const CLIMATE = DATA.climate_placeholder;
    const V = DATA.variables;
    const ESSENTIAL = new Set(DATA.essential_groups);

    function value(values, key) {
      return Object.prototype.hasOwnProperty.call(values, key) ? values[key] : BY[key].default;
    }
    function lower(x) { return typeof x === 'string' ? x.toLowerCase() : x; }
    function source(values) { return String(value(values, 'project.climate') || 'era5').toLowerCase(); }
    function realKey(key, values) { return key.replace(CLIMATE, 'climate.' + source(values)); }

    function applies(key, values) {
      const when = BY[key].when;
      if (!when) return true;
      const v = lower(value(values, when[0]));
      return when[1].some(function (a) { return lower(a) === v; });
    }

    function isToposub(values) {
      return ['toposub', 'cluster', 'clusters'].indexOf(String(value(values, 'sampling.method')).toLowerCase()) >= 0;
    }
    function isPoints(values) {
      return ['points', 'point'].indexOf(String(value(values, 'sampling.method')).toLowerCase()) >= 0;
    }
    function required(key, values) {
      const r = BY[key].required;
      return r === true || (r === 'toposub' && isToposub(values)) || (r === 'points' && isPoints(values));
    }
    function empty(v) {
      return v === null || v === undefined || v === '' ||
        (typeof v === 'object' && !Array.isArray(v) && Object.keys(v).length === 0);
    }
    function isNumber(v) { return typeof v === 'number' && isFinite(v); }
    function isDate(v) { return typeof v === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(v) && !isNaN(Date.parse(v)); }
    function exportNames(v) {
      const list = Array.isArray(v) ? v : (empty(v) ? [] : [v]);
      return list.map(function (e) { return typeof e === 'object' ? Object.keys(e)[0] : String(e); });
    }

    // problems of one value, as config_schema._check_value and the checks of variables and exports
    function check(key, v, values) {
      const k = BY[key];
      const out = [];
      if (empty(v)) {
        if (required(key, values)) out.push('required');
        return out;
      }
      if (key === 'outputs.variables') {
        targetsOf(v).forEach(function (t) {
          if (V.known.indexOf(t) < 0) out.push(t + ' is not a downscaled variable');
        });
        return out;
      }
      if (key === 'outputs.exports') {
        exportNames(v).forEach(function (e) {
          if (!(e.toLowerCase() in V.exports)) out.push(e + ' is not an export');
        });
        return out;
      }
      const types = k.types;
      if (k.choices.length && typeof v === 'string') {
        const ok = k.choices.map(lower).indexOf(v.toLowerCase()) >= 0;
        if (!ok) out.push(JSON.stringify(v) + ' is not one of ' + k.choices.join(', ') +
          (types.indexOf('int') >= 0 || types.indexOf('float') >= 0 ? ' or a number' : ''));
        return out;
      }
      if (types.length) {
        let ok = false;
        types.forEach(function (t) {
          if (t === 'int' && Number.isInteger(v)) ok = true;
          if (t === 'float' && isNumber(v)) ok = true;
          if (t === 'bool' && typeof v === 'boolean') ok = true;
          if ((t === 'str' || t === 'path') && typeof v === 'string') ok = true;
          if (t === 'date' && (isDate(v) || typeof v === 'string')) ok = true;
          if (t === 'list' && Array.isArray(v)) ok = true;
          if (t === 'dict' && typeof v === 'object' && !Array.isArray(v)) ok = true;
        });
        if (typeof v === 'boolean' && types.indexOf('bool') < 0) ok = false;
        if (!ok) { out.push('expected ' + types.join(' or ')); return out; }
      }
      if (types.indexOf('date') >= 0 && !isDate(v)) out.push(JSON.stringify(v) + ' is not a date (YYYY-MM-DD)');
      if (isNumber(v)) {
        if (k.minimum !== null && v < k.minimum) out.push(v + ' is below ' + k.minimum);
        if (k.maximum !== null && v > k.maximum) out.push(v + ' is above ' + k.maximum);
      }
      return out;
    }

    // problems of the whole configuration: each key, and the keys depending on each other
    function checkAll(values) {
      const out = {};
      KEYS.forEach(function (k) {
        if (!applies(k.key, values)) return;
        const p = check(k.key, value(values, k.key), values);
        if (p.length) out[k.key] = p;
      });
      const start = value(values, 'project.start');
      const end = value(values, 'project.end');
      if (isDate(start) && isDate(end) && end < start) {
        (out['project.end'] = out['project.end'] || []).push('the last day is before the first');
      }
      const terrain = lower(value(values, 'toposcale.wind_downscaling.terrain'));
      const blend = value(values, 'toposcale.wind_downscaling.surface_blend');
      if (terrain === 'helbig' && typeof blend !== 'string' && !blend) {
        (out['toposcale.wind_downscaling.terrain'] = out['toposcale.wind_downscaling.terrain'] || []).push(
          'helbig downscales the ERA5 10 m wind of the blend: set surface_blend to 1 (the method of Helbig et al. ' +
          '2017), or to surface_effect');
      }
      if (!out['outputs.variables']) {
        try {
          needsOf(values);
        } catch (e) {
          out['outputs.variables'] = [e.message];
        }
      }
      return out;
    }

    // ------------------------------------------------------------------- what the target variables take
    function targetsOf(variables) {
      if (variables === null || variables === undefined || variables === 'all' ||
          (Array.isArray(variables) && variables.length === 1 && variables[0] === 'all')) return V.outputs.slice();
      if (typeof variables === 'string') return [variables];
      return variables.slice();
    }

    function rule(v, surfaceEffect, windOptions) {
      if (surfaceEffect && (v === 't' || v === 'q')) {
        const base = V.rules[v];
        const uses = new Set(base.uses);
        V.surface_rule.uses.forEach(function (u) { if (u !== v) uses.add(u); });
        return {uses: Array.from(uses), plev: Array.from(new Set(base.plev.concat(V.surface_rule.plev))),
                surf: V.surface_rule.surf, dem: [], solar: false};
      }
      if (windOptions && (v === 'u' || v === 'v')) {
        return {uses: [v === 'u' ? 'v' : 'u'], plev: ['z', 'u', 'v'], surf: [], dem: [], solar: false};
      }
      return V.rules[v];
    }

    // as variables.resolve()
    function resolve(variables, o) {
      o = o || {};
      let terrain = o.wind_terrain;
      if (terrain === true) terrain = 'liston_elder';
      if (!terrain) terrain = 'none';
      const targets = targetsOf(variables);
      const bad = targets.filter(function (t) { return V.known.indexOf(t) < 0; });
      if (bad.length) throw new Error('outputs.variables: ' + bad.join(', ') + ' not downscaled variables');
      if (!(o.surface_effect || o.diagnostics) &&
          targets.some(function (t) { return V.surface_diagnostics.indexOf(t) >= 0; })) {
        throw new Error('outputs.variables: ' + V.surface_diagnostics.join(', ') + ' are diagnostics of the ' +
          'surface effect: set toposcale.surface_effect.method or diagnostics');
      }
      const added = {};
      const addedOrder = [];
      function add(names, why) {
        const fresh = names.filter(function (v) { return targets.indexOf(v) < 0; });
        if (fresh.length) {
          fresh.forEach(function (v) { targets.push(v); });
          if (!(why in added)) { added[why] = []; addedOrder.push(why); }
          added[why] = added[why].concat(fresh);
        }
      }
      (o.exports || []).forEach(function (e) { add(e[1], 'the ' + e[0] + ' export'); });
      if (o.terrain_albedo && targets.some(function (t) { return V.shortwave.indexOf(t) >= 0; })) {
        add(['SW_terrain'], 'SW_terrain_albedo');
      }
      if (o.diagnostics && targets.some(function (t) { return ['t', 'q'].concat(V.longwave).indexOf(t) >= 0; })) {
        add(V.surface_diagnostics.slice(), 'the surface-effect diagnostics');
      }
      const windOptions = Boolean(o.wind_blend) || terrain !== 'none';
      const compute = new Set();
      const todo = targets.slice();
      while (todo.length) {
        const v = todo.pop();
        if (compute.has(v)) continue;
        compute.add(v);
        rule(v, o.surface_effect, windOptions).uses.forEach(function (u) { todo.push(u); });
      }
      const plev = new Set(), surf = new Set(), dem = new Set();
      let solar = false;
      compute.forEach(function (v) {
        const r = rule(v, o.surface_effect, windOptions);
        r.plev.forEach(function (x) { plev.add(x); });
        r.surf.forEach(function (x) { surf.add(x); });
        r.dem.forEach(function (x) { dem.add(x); });
        solar = solar || r.solar;
        if (v === 'u' || v === 'v') {
          if (o.wind_blend || terrain === 'helbig') { surf.add('u10'); surf.add('v10'); }
          if (terrain === 'liston_elder') { dem.add('slope'); dem.add('aspect'); }
        }
        if (V.shortwave.indexOf(v) >= 0 && o.direct_diffuse === 'era5') surf.add('fdir');
      });
      const featureDem = {aspect_cos: ['aspect'], aspect_sin: ['aspect'], slope: ['slope'], svf: ['svf']};
      (o.features || []).forEach(function (f) { (featureDem[f] || []).forEach(function (x) { dem.add(x); }); });
      const order = V.outputs.concat(['SW_terrain']).concat(V.surface_diagnostics);
      const sorted = Array.from(new Set(targets)).sort(function (a, b) { return order.indexOf(a) - order.indexOf(b); });
      return {targets: sorted, compute: Array.from(compute).sort(),
              plev: V.plev.filter(function (x) { return plev.has(x); }),
              surf: V.surf.filter(function (x) { return surf.has(x); }),
              dem: Array.from(dem).sort(), solar: solar,
              added: addedOrder.map(function (w) { return [w, added[w]]; })};
    }

    // as variables.from_config()
    function needsOf(values) {
      const blend = value(values, 'toposcale.wind_downscaling.surface_blend');
      const albedo = value(values, 'toposcale.SW_terrain_albedo');
      const exports = exportNames(value(values, 'outputs.exports')).map(function (e) {
        const n = e.toLowerCase();
        return [n, (V.exports[n] || {variables: []}).variables];
      });
      const features = isToposub(values) ? Object.keys(value(values, 'sampling.toposub.clustering_features') || {}) : [];
      return resolve(value(values, 'outputs.variables'), {
        surface_effect: String(value(values, 'toposcale.surface_effect.method') || 'none').toLowerCase() !== 'none',
        diagnostics: Boolean(value(values, 'toposcale.surface_effect.diagnostics')),
        wind_blend: blend === 'surface_effect' || (typeof blend === 'number' && blend > 0),
        wind_terrain: String(value(values, 'toposcale.wind_downscaling.terrain') || 'none').toLowerCase(),
        direct_diffuse: String(value(values, 'toposcale.direct_diffuse') || 'empirical').toLowerCase(),
        terrain_albedo: typeof albedo === 'number' && albedo > 0,
        exports: exports, features: features});
    }

    // as Needs.describe()
    function describe(n) {
      const lines = ['downscaled: ' + n.targets.join(', ')];
      n.added.forEach(function (a) { lines.push('added for ' + a[0] + ': ' + a[1].join(', ')); });
      lines.push('ERA5 pressure levels: ' + (n.plev.join(', ') || 'none'));
      lines.push('ERA5 surface: ' + (n.surf.join(', ') || 'none'));
      lines.push('DEM parameters: ' + ['elevation'].concat(n.dem).join(', '));
      lines.push('horizons and solar geometry: ' + (n.solar ? 'yes' : 'not needed'));
      return lines;
    }

    // ------------------------------------------------------------------- config.yml
    const RESERVED = /^(true|false|yes|no|on|off|null|y|n|~)$/i;
    function scalar(v) {
      if (v === null || v === undefined) return 'null';
      if (typeof v === 'boolean') return v ? 'true' : 'false';
      if (typeof v === 'number') return String(v);
      const s = String(v);
      if (isDate(s)) return s;
      const quote = s === '' || RESERVED.test(s) || /^[-+]?(\d|\.\d)/.test(s) && !isNaN(Number(s)) ||
        /^[-?:,\[\]{}#&*!|>'"%@`\s]/.test(s) || /[:#]\s|\s$|:$/.test(s) || /^\d+(\.\d+)?e[-+]?\d+$/i.test(s) ||
        /^0[xo]/i.test(s) || /^[-+]?\.(inf|nan)$/i.test(s);
      return quote ? "'" + s.replace(/'/g, "''") + "'" : s;
    }
    function flow(v) {
      if (Array.isArray(v)) return '[' + v.map(flow).join(', ') + ']';
      if (v !== null && typeof v === 'object') {
        return '{' + Object.keys(v).map(function (k) { return scalar(k) + ': ' + flow(v[k]); }).join(', ') + '}';
      }
      return scalar(v);
    }
    function same(a, b) { return JSON.stringify(a) === JSON.stringify(b); }

    // the keys to write: those that differ from their default, and the required ones
    function changed(values) {
      const out = {};
      KEYS.forEach(function (k) {
        if (!Object.prototype.hasOwnProperty.call(values, k.key)) return;
        const v = values[k.key];
        if (!applies(k.key, values) && !required(k.key, values)) return;
        if (empty(v) && !required(k.key, values)) return;
        if (required(k.key, values) || !same(v, k.default)) out[k.key] = v;
      });
      return out;
    }

    function toYaml(values, header) {
      const pick = changed(values);
      const order = KEYS.map(function (k) { return k.key; });
      const schemaOrder = DATA.schema_order || order;
      const keys = Object.keys(pick).sort(function (a, b) { return schemaOrder.indexOf(a) - schemaOrder.indexOf(b); });
      const tree = {};
      keys.forEach(function (key) {
        const parts = realKey(key, values).split('.');
        let node = tree;
        parts.slice(0, -1).forEach(function (p) { node = node[p] = node[p] || {__node: true}; });
        node[parts[parts.length - 1]] = {__key: key, __value: pick[key]};
      });
      const lines = (header || []).map(function (h) { return '# ' + h; });
      (function emit(node, depth) {
        Object.keys(node).forEach(function (name) {
          if (name === '__node') return;
          const item = node[name];
          const pad = '  '.repeat(depth);
          if (item.__node) {
            if (depth === 0 && lines.length) lines.push('');
            lines.push(pad + name + ':');
            emit(item, depth + 1);
            return;
          }
          let line = pad + name + ': ' + flow(item.__value);
          const help = BY[item.__key].help;
          if (help) line = (line + ' '.repeat(Math.max(1, 40 - line.length))) + ' # ' + help;
          lines.push(line);
        });
      })(tree, 0);
      return lines.join('\n') + '\n';
    }

    return {DATA: DATA, KEYS: KEYS, BY: BY, value: value, applies: applies, required: required, check: check,
            checkAll: checkAll, resolve: resolve, needsOf: needsOf, describe: describe, toYaml: toYaml,
            changed: changed, realKey: realKey, scalar: scalar, essential: ESSENTIAL};
  }

  if (typeof module !== 'undefined' && module.exports) {
    module.exports = core;
    return;
  }
  root.TPSBuilderCore = core;

  // =============================================================================================== page
  function el(tag, attrs, children) {
    const e = document.createElement(tag);
    Object.keys(attrs || {}).forEach(function (k) {
      if (k === 'text') e.textContent = attrs[k];
      else if (k === 'class') e.className = attrs[k];
      else e.setAttribute(k, attrs[k]);
    });
    (children || []).forEach(function (c) { if (c) e.appendChild(typeof c === 'string' ? document.createTextNode(c) : c); });
    return e;
  }

  function show(v) {
    if (v === null || v === undefined) return '';
    if (Array.isArray(v)) return v.map(show).join(', ');
    if (typeof v === 'object') return Object.keys(v).map(function (k) { return k + ': ' + show(v[k]); }).join(', ');
    return String(v);
  }

  // text typed in a field -> value of the key
  function parse(text, k) {
    const t = text.trim();
    if (t === '') return null;
    const types = k.types;
    function num(s) { return /^[-+]?(\d+\.?\d*|\.\d+)(e[-+]?\d+)?$/i.test(s) ? Number(s) : s; }
    if (types.indexOf('dict') >= 0 && (types.indexOf('list') < 0 || t.indexOf(':') >= 0)) {
      const out = {};
      t.replace(/^\{|\}$/g, '').split(',').forEach(function (pair) {
        const i = pair.indexOf(':');
        if (i > 0) out[pair.slice(0, i).trim().replace(/^['"]|['"]$/g, '')] = num(pair.slice(i + 1).trim());
      });
      return out;
    }
    if (types.indexOf('list') >= 0 && types.indexOf('str') < 0) {
      return t.replace(/^\[|\]$/g, '').split(/[,\s]+/).filter(Boolean).map(num);
    }
    if (types.indexOf('int') >= 0 || types.indexOf('float') >= 0) {
      const n = num(t);
      if (typeof n === 'number') return n;
    }
    return t;
  }

  function mount(container, DATA) {
    const C = core(DATA);
    const values = {};
    const fields = {};
    const form = el('div', {class: 'tpsb-form'});
    const side = el('aside', {class: 'tpsb-side'});
    container.appendChild(form);
    container.appendChild(side);

    function set(key, v) {
      if (v === null || v === undefined || JSON.stringify(v) === JSON.stringify(C.BY[key].default)) {
        delete values[key];          // the default
      } else {
        values[key] = v;
      }
      refresh();
    }

    function labelOf(k) {
      const key = C.realKey(k.key, values);
      return el('label', {for: 'tpsb-' + k.key}, [el('code', {text: key}),
        C.required(k.key, values) ? el('span', {class: 'tpsb-req', text: 'required'}) : null]);
    }

    function input(k) {
      const id = 'tpsb-' + k.key;
      const types = k.types;
      let node;
      if (k.key === 'outputs.variables') return variablesField(k);
      if (k.key === 'outputs.exports') return exportsField(k);
      if (types.length === 1 && types[0] === 'bool') {
        node = el('input', {type: 'checkbox', id: id});
        node.checked = Boolean(k.default);
        node.addEventListener('change', function () { set(k.key, node.checked); });
        node.read = function (v) { node.checked = Boolean(v); };
        return node;
      }
      if (k.choices.length && types.every(function (t) { return t === 'str' || t === 'bool'; })) {
        node = el('select', {id: id});
        const opts = (types.indexOf('bool') >= 0 ? ['false', 'true'] : []).concat(k.choices);
        opts.forEach(function (o) { node.appendChild(el('option', {value: o, text: o})); });
        node.addEventListener('change', function () {
          const v = node.value === 'true' ? true : node.value === 'false' ? false : node.value;
          set(k.key, v);
        });
        node.read = function (v) { node.value = typeof v === 'boolean' ? String(v) : String(v); };
        return node;
      }
      if (types.indexOf('date') >= 0) {
        node = el('input', {type: 'date', id: id});
      } else {
        node = el('input', {type: 'text', id: id, spellcheck: 'false', autocomplete: 'off'});
        if (k.choices.length) {
          const list = el('datalist', {id: id + '-list'});
          k.choices.forEach(function (c) { list.appendChild(el('option', {value: c})); });
          node.setAttribute('list', id + '-list');
          node.list_ = list;
        }
      }
      node.placeholder = k.default === null ? (C.required(k.key, values) ? 'required' : 'not set') : show(k.default);
      node.addEventListener('input', function () { set(k.key, parse(node.value, k)); });
      node.read = function (v) { if (document.activeElement !== node) node.value = show(v); };
      return node;
    }

    function variablesField(k) {
      const box = el('div', {class: 'tpsb-chips', id: 'tpsb-' + k.key});
      const all = el('label', {class: 'tpsb-chip tpsb-all'}, [el('input', {type: 'checkbox'}), 'all']);
      box.appendChild(all);
      const checks = {};
      DATA.variables.known.forEach(function (v) {
        const c = el('input', {type: 'checkbox', value: v});
        checks[v] = c;
        box.appendChild(el('label', {class: 'tpsb-chip', title: DATA.variables.names[v] || ''}, [c, v]));
      });
      function update() {
        if (all.firstChild.checked) { set(k.key, 'all'); return; }
        const list = DATA.variables.known.filter(function (v) { return checks[v].checked; });
        set(k.key, list.length ? list : 'all');
      }
      box.addEventListener('change', function (e) {
        if (e.target === all.firstChild && all.firstChild.checked) {
          Object.keys(checks).forEach(function (v) { checks[v].checked = false; });
        } else if (e.target !== all.firstChild) {
          all.firstChild.checked = false;
        }
        update();
      });
      box.read = function (v) {
        const list = C.value(values, k.key);
        all.firstChild.checked = list === 'all';
        Object.keys(checks).forEach(function (n) { checks[n].checked = Array.isArray(list) && list.indexOf(n) >= 0; });
      };
      return box;
    }

    function exportsField(k) {
      const box = el('div', {class: 'tpsb-chips', id: 'tpsb-' + k.key});
      const checks = {};
      Object.keys(DATA.variables.exports).forEach(function (name) {
        const c = el('input', {type: 'checkbox', value: name});
        checks[name] = c;
        box.appendChild(el('label', {class: 'tpsb-chip', title: DATA.variables.exports[name].help}, [c, name]));
      });
      box.addEventListener('change', function () {
        set(k.key, Object.keys(checks).filter(function (n) { return checks[n].checked; }));
      });
      box.read = function () {
        const list = C.value(values, k.key) || [];
        Object.keys(checks).forEach(function (n) { checks[n].checked = list.indexOf(n) >= 0; });
      };
      return box;
    }

    // groups
    DATA.groups.forEach(function (title) {
      const keys = C.KEYS.filter(function (k) { return k.group === title; });
      if (!keys.length) return;
      const essential = C.essential.has(title);
      const body = el('div', {class: 'tpsb-keys'});
      const count = el('span', {class: 'tpsb-count'});
      const box = essential ? el('section', {class: 'tpsb-group'}, [el('h3', {text: title}), body]) :
        el('details', {class: 'tpsb-group'}, [el('summary', {}, [title, count]), body]);
      keys.forEach(function (k) {
        const field = input(k);
        const err = el('p', {class: 'tpsb-err'});
        const row = el('div', {class: 'tpsb-key'}, [labelOf(k), field, field.list_ || null,
          el('p', {class: 'tpsb-help', text: k.help}), err]);
        fields[k.key] = {row: row, field: field, err: err, label: row.firstChild, group: count};
        body.appendChild(row);
      });
      form.appendChild(box);
    });

    // side: what it takes, config.yml
    const needs = el('pre', {class: 'tpsb-needs'});
    const yaml = el('pre', {class: 'tpsb-yaml'});
    const status = el('p', {class: 'tpsb-status'});
    const download = el('button', {type: 'button', class: 'md-button md-button--primary', text: 'Download config.yml'});
    const copy = el('button', {type: 'button', class: 'md-button', text: 'Copy'});
    const reset = el('button', {type: 'button', class: 'md-button', text: 'Reset'});
    side.appendChild(el('h3', {text: 'What the target variables take'}));
    side.appendChild(needs);
    side.appendChild(el('h3', {text: 'config.yml'}));
    side.appendChild(status);
    side.appendChild(el('div', {class: 'tpsb-buttons'}, [download, copy, reset]));
    side.appendChild(yaml);

    const header = ['TopoPyScale ' + DATA.version + ' project, written by the config builder. Every key not given ' +
                    'here takes its default;', 'all keys, defaults and options: ' +
                    'https://topopyscale.readthedocs.io/en/latest/03_configurationFile/'];
    // a page embedded in another (a sandboxed preview) cannot start downloads: Copy only
    let embedded = false;
    try { embedded = window.self !== window.top; } catch (e) { embedded = true; }
    download.hidden = embedded;
    download.addEventListener('click', function () {
      const blob = new Blob([C.toYaml(values, header)], {type: 'text/yaml'});
      const a = el('a', {href: URL.createObjectURL(blob), download: 'config.yml'});
      document.body.appendChild(a);
      a.click();
      a.remove();
    });
    copy.addEventListener('click', function () {
      navigator.clipboard.writeText(C.toYaml(values, header)).then(function () {
        copy.textContent = 'Copied';
        setTimeout(function () { copy.textContent = 'Copy'; }, 1500);
      }, function () {
        copy.textContent = 'Select the text below';
        setTimeout(function () { copy.textContent = 'Copy'; }, 2500);
      });
    });
    reset.addEventListener('click', function () {
      Object.keys(values).forEach(function (k) { delete values[k]; });
      Object.keys(fields).forEach(function (k) { if (fields[k].field.value !== undefined) fields[k].field.value = ''; });
      refresh();
    });

    function refresh() {
      const problems = C.checkAll(values);
      const counts = {};
      C.KEYS.forEach(function (k) {
        const f = fields[k.key];
        const on = C.applies(k.key, values);
        f.row.hidden = !on;
        f.label.firstChild.textContent = C.realKey(k.key, values);
        const req = f.label.querySelector('.tpsb-req');
        if (C.required(k.key, values) && !req) f.label.appendChild(el('span', {class: 'tpsb-req', text: 'required'}));
        if (!C.required(k.key, values) && req) req.remove();
        if (f.field.read) f.field.read(C.value(values, k.key));
        const p = on ? (problems[k.key] || []) : [];
        f.err.textContent = p.join('; ');
        f.row.classList.toggle('tpsb-bad', p.length > 0);
        f.row.classList.toggle('tpsb-set', Object.prototype.hasOwnProperty.call(values, k.key));
        if (Object.prototype.hasOwnProperty.call(values, k.key)) counts[k.group] = (counts[k.group] || 0) + 1;
      });
      C.KEYS.forEach(function (k) {
        const n = counts[k.group] || 0;
        fields[k.key].group.textContent = n ? ' (' + n + ' changed)' : '';
      });
      try {
        needs.textContent = C.describe(C.needsOf(values)).join('\n');
      } catch (e) {
        needs.textContent = e.message;
      }
      const n = Object.keys(problems).length;
      status.textContent = n ? n + ' key' + (n > 1 ? 's' : '') + ' to fix (in red)' :
        'Valid. Save it as config.yml in the project folder, then: topopyscale check config.yml';
      status.className = 'tpsb-status ' + (n ? 'tpsb-status-bad' : 'tpsb-status-ok');
      download.disabled = n > 0;
      yaml.textContent = C.toYaml(values, header);
    }
    refresh();
  }

  function start() {
    const container = document.getElementById('tps-builder');
    if (container && root.TPS_CONFIG && !container.dataset.mounted) {
      container.dataset.mounted = '1';
      mount(container, root.TPS_CONFIG);
    }
  }
  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', start);
  else start();
  // mkdocs-material instant navigation
  if (root.document$ && root.document$.subscribe) root.document$.subscribe(start);
})(typeof window !== 'undefined' ? window : this);
