(() => {
    'use strict';

    // ----------------------------------------------------
    // Constants & Storage Keys
    // ----------------------------------------------------
    const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;
    const STORAGE_KEYS = {
        theme: 'cvpro_theme',
        history: 'cvpro_analysis_history',
        chats: 'cvpro_chat_sessions',
        activeChat: 'cvpro_active_chat_id',
    };

    const SAMPLE_JD = `We are hiring a Full-Stack Software Engineer to build and scale modern web applications.

Requirements:
- 2+ years of experience with Python (Flask or Django), JavaScript, HTML, CSS, and REST APIs.
- Strong SQL fundamentals (PostgreSQL or MySQL) and familiarity with Git and CI/CD workflows.
- Experience with React or modern frontend state management, responsive design, and accessibility.
- Ability to write automated tests, optimize performance, and collaborate in Agile/Scrum teams.
- Bonus: Docker, AWS/GCP cloud deployment, TypeScript, or AI/NLP integration experience.`;

    // ----------------------------------------------------
    // App State
    // ----------------------------------------------------
    const state = {
        activeView: 'candidate',
        aiStatus: {
            ai_configured: false,
            provider: 'local',
            provider_label: 'Smart Local Mode',
            model: null,
            max_upload_mb: 10,
        },
        candidateFile: null,
        candidateReport: null,
        activeResumeText: '',
        activeResumeName: '',
        activeJdText: '',
        recruiterFiles: [],
        recruiterBatch: null,
        chatSessions: [],
        activeChatId: null,
        isChatSending: false,
        history: [],
    };

    // ----------------------------------------------------
    // Utility Helpers (XSS-Safe)
    // ----------------------------------------------------
    const $ = (id) => document.getElementById(id);

    function escapeHtml(value) {
        return String(value ?? '')
            .replace(/&/g, '&amp;')
            .replace(/</g, '&lt;')
            .replace(/>/g, '&gt;')
            .replace(/"/g, '&quot;')
            .replace(/'/g, '&#39;');
    }

    function formatBytes(bytes) {
        if (!bytes) return '0 B';
        const units = ['B', 'KB', 'MB', 'GB'];
        const i = Math.min(Math.floor(Math.log(bytes) / Math.log(1024)), units.length - 1);
        return `${(bytes / Math.pow(1024, i)).toFixed(i === 0 ? 0 : 1)} ${units[i]}`;
    }

    function countWords(text) {
        const trimmed = (text || '').trim();
        return trimmed ? trimmed.split(/\s+/).length : 0;
    }

    function formatTime(isoString) {
        try {
            const d = new Date(isoString);
            return d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        } catch {
            return '';
        }
    }

    function formatDateTime(isoString) {
        try {
            const d = new Date(isoString);
            return d.toLocaleDateString([], { day: '2-digit', month: 'short', year: 'numeric' }) +
                ' · ' + d.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
        } catch {
            return '';
        }
    }

    function uid(prefix = 'id') {
        return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`;
    }

    function scoreTier(score) {
        if (score >= 70) return { cls: 'score-good', badge: 'badge-success', callout: 'callout-good', label: 'Strong' };
        if (score >= 40) return { cls: 'score-avg', badge: 'badge-warning', callout: 'callout-warning', label: 'Moderate' };
        return { cls: 'score-poor', badge: 'badge-danger', callout: 'callout-danger', label: 'Needs Work' };
    }

    function isPdfFile(file) {
        if (!file) return false;
        const nameOk = (file.name || '').toLowerCase().endsWith('.pdf');
        const typeOk = !file.type || file.type === 'application/pdf';
        return nameOk && typeOk;
    }

    function safeStorageGet(key, fallback) {
        try {
            const raw = localStorage.getItem(key);
            return raw ? JSON.parse(raw) : fallback;
        } catch {
            return fallback;
        }
    }

    function safeStorageSet(key, value) {
        try {
            localStorage.setItem(key, JSON.stringify(value));
            return true;
        } catch {
            return false;
        }
    }

    function showToast(title, message, type = 'info') {
        const container = $('toast-container');
        if (!container) return;
        const toast = document.createElement('div');
        toast.className = `toast toast-${type}`;

        const titleEl = document.createElement('div');
        titleEl.className = 'toast-title';
        titleEl.textContent = title;

        const msgEl = document.createElement('div');
        msgEl.className = 'toast-msg';
        msgEl.textContent = message;

        toast.appendChild(titleEl);
        toast.appendChild(msgEl);
        container.appendChild(toast);

        setTimeout(() => {
            toast.style.opacity = '0';
            toast.style.transition = 'opacity 0.2s ease';
            setTimeout(() => toast.remove(), 220);
        }, 3800);
    }

    function copyText(text, label = 'Copied') {
        if (!text) return;
        if (navigator.clipboard && navigator.clipboard.writeText) {
            navigator.clipboard.writeText(text)
                .then(() => showToast(label, 'Copied to clipboard.', 'success'))
                .catch(() => showToast('Copy Failed', 'Could not access clipboard.', 'error'));
        } else {
            const ta = document.createElement('textarea');
            ta.value = text;
            document.body.appendChild(ta);
            ta.select();
            try {
                document.execCommand('copy');
                showToast(label, 'Copied to clipboard.', 'success');
            } catch {
                showToast('Copy Failed', 'Please copy manually.', 'error');
            }
            ta.remove();
        }
    }

    // Safe Markdown -> HTML renderer (escapes everything first!)
    function renderSafeMarkdown(markdown) {
        const src = String(markdown ?? '').replace(/\r\n/g, '\n');
        const codeBlocks = [];

        // Extract fenced code blocks before escaping inline content
        const withPlaceholders = src.replace(/```([a-zA-Z0-9_+-]*)\n([\s\S]*?)```/g, (_m, lang, code) => {
            const idx = codeBlocks.length;
            codeBlocks.push({ lang: (lang || 'code').trim(), code: code.replace(/\n$/, '') });
            return `\u0000CODEBLOCK_${idx}\u0000`;
        });

        const renderInline = (line) => {
            let safe = escapeHtml(line);
            safe = safe.replace(/`([^`]+)`/g, '<code>$1</code>');
            safe = safe.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
            safe = safe.replace(/\*([^*]+)\*/g, '<em>$1</em>');
            safe = safe.replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_m, text, url) => {
                return `<a href="${url}" target="_blank" rel="noopener noreferrer">${text}</a>`;
            });
            return safe;
        };

        const lines = withPlaceholders.split('\n');
        const out = [];
        let listType = null;
        let inQuote = false;

        const closeList = () => {
            if (listType) {
                out.push(`</${listType}>`);
                listType = null;
            }
        };
        const closeQuote = () => {
            if (inQuote) {
                out.push('</blockquote>');
                inQuote = false;
            }
        };

        for (const rawLine of lines) {
            const line = rawLine.trim();

            const cbMatch = line.match(/^\u0000CODEBLOCK_(\d+)\u0000$/);
            if (cbMatch) {
                closeList();
                closeQuote();
                const block = codeBlocks[Number(cbMatch[1])];
                const langLabel = escapeHtml(block.lang);
                const codeSafe = escapeHtml(block.code);
                out.push(
                    `<div class="code-block-wrap">` +
                        `<div class="code-block-header"><span>${langLabel}</span>` +
                        `<button type="button" class="copy-code-btn">Copy</button></div>` +
                        `<pre><code>${codeSafe}</code></pre>` +
                    `</div>`
                );
                continue;
            }

            if (!line) {
                closeList();
                closeQuote();
                continue;
            }

            const bulletMatch = rawLine.match(/^\s*[-*•]\s+(.*)$/);
            if (bulletMatch) {
                closeQuote();
                if (listType !== 'ul') {
                    closeList();
                    out.push('<ul>');
                    listType = 'ul';
                }
                out.push(`<li>${renderInline(bulletMatch[1])}</li>`);
                continue;
            }

            const numMatch = rawLine.match(/^\s*\d+\.\s+(.*)$/);
            if (numMatch) {
                closeQuote();
                if (listType !== 'ol') {
                    closeList();
                    out.push('<ol>');
                    listType = 'ol';
                }
                out.push(`<li>${renderInline(numMatch[1])}</li>`);
                continue;
            }

            const quoteMatch = rawLine.match(/^\s*>\s?(.*)$/);
            if (quoteMatch) {
                closeList();
                if (!inQuote) {
                    out.push('<blockquote>');
                    inQuote = true;
                }
                out.push(`<p>${renderInline(quoteMatch[1])}</p>`);
                continue;
            }

            closeList();
            closeQuote();
            out.push(`<p>${renderInline(rawLine)}</p>`);
        }

        closeList();
        closeQuote();
        return out.join('');
    }

    // ----------------------------------------------------
    // Theme & Navigation
    // ----------------------------------------------------
    function applyTheme(theme) {
        const next = theme === 'light' ? 'light' : 'dark';
        document.documentElement.setAttribute('data-theme', next);
        safeStorageSet(STORAGE_KEYS.theme, next);
        document.querySelectorAll('[data-set-theme]').forEach((btn) => {
            btn.classList.toggle('active', btn.dataset.setTheme === next);
        });
    }

    function navigateTo(view) {
        const valid = ['candidate', 'recruiter', 'assistant', 'history'];
        const target = valid.includes(view) ? view : 'candidate';
        state.activeView = target;

        valid.forEach((name) => {
            const viewEl = $(`view-${name}`);
            const navEl = $(`nav-${name}`);
            const isActive = name === target;
            if (viewEl) viewEl.hidden = !isActive;
            if (navEl) {
                navEl.classList.toggle('active', isActive);
                if (isActive) navEl.setAttribute('aria-current', 'page');
                else navEl.removeAttribute('aria-current');
            }
        });

        // Close mobile menu after navigating
        const nav = $('primary-nav');
        const menuBtn = $('mobile-menu-btn');
        if (nav) nav.classList.remove('open');
        if (menuBtn) menuBtn.setAttribute('aria-expanded', 'false');

        if (target === 'history') renderHistory();
        if (target === 'assistant') {
            updateResumeContextPill();
            scrollChatToBottom();
        }
        window.history.replaceState(null, '', `#${target}`);
    }

    // ----------------------------------------------------
    // Backend AI Status
    // ----------------------------------------------------
    async function loadAiStatus() {
        try {
            const res = await fetch('/api/status');
            if (res.ok) {
                const data = await res.json();
                state.aiStatus = data;
            }
        } catch (err) {
            console.warn('Could not fetch /api/status:', err);
        }
        renderAiStatusUI();
    }

    function renderAiStatusUI() {
        const s = state.aiStatus;
        const dot = $('header-ai-dot');
        const label = $('header-ai-label');
        const subtitle = $('chat-mode-subtitle');
        const banner = $('chat-local-banner');
        const settingsProvider = $('settings-provider-label');
        const settingsModel = $('settings-model-label');
        const settingsLimit = $('settings-upload-limit');

        if (dot) dot.classList.toggle('live', Boolean(s.ai_configured));
        if (label) label.textContent = s.provider_label || 'Smart Local Mode';
        if (subtitle) {
            subtitle.textContent = s.ai_configured
                ? `General-purpose AI · ${s.provider_label}${s.model ? ` (${s.model})` : ''}`
                : 'General-purpose assistant · Smart Local Mode (no API key configured)';
        }
        if (banner) banner.hidden = Boolean(s.ai_configured);
        if (settingsProvider) settingsProvider.textContent = s.provider_label || 'Smart Local Mode';
        if (settingsModel) settingsModel.textContent = s.model || 'Offline built-in assistant';
        if (settingsLimit) settingsLimit.textContent = `${s.max_upload_mb || 10} MB`;
    }

    // ----------------------------------------------------
    // Dropzone Wiring (Keyboard & Drag-and-Drop Safe)
    // ----------------------------------------------------
    function setupDropzone(zoneEl, inputEl, onFiles) {
        const openPicker = () => inputEl.click();

        zoneEl.addEventListener('click', (e) => {
            if (e.target.closest('button')) return;
            openPicker();
        });

        zoneEl.addEventListener('keydown', (e) => {
            if (e.target.closest('button')) return;
            if (e.key === 'Enter' || e.key === ' ') {
                e.preventDefault();
                openPicker();
            }
        });

        inputEl.addEventListener('click', (e) => e.stopPropagation());
        inputEl.addEventListener('change', (e) => {
            if (e.target.files && e.target.files.length) {
                onFiles(Array.from(e.target.files));
            }
            inputEl.value = '';
        });

        ['dragenter', 'dragover'].forEach((evt) => {
            zoneEl.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                zoneEl.classList.add('dragover');
            });
        });

        ['dragleave', 'drop'].forEach((evt) => {
            zoneEl.addEventListener(evt, (e) => {
                e.preventDefault();
                e.stopPropagation();
                zoneEl.classList.remove('dragover');
            });
        });

        zoneEl.addEventListener('drop', (e) => {
            const files = e.dataTransfer ? Array.from(e.dataTransfer.files) : [];
            if (files.length) onFiles(files);
        });
    }

    // ----------------------------------------------------
    // Candidate Analyzer
    // ----------------------------------------------------
    function setFormError(elId, msg) {
        const el = $(elId);
        if (!el) return;
        if (msg) {
            el.textContent = msg;
            el.hidden = false;
        } else {
            el.textContent = '';
            el.hidden = true;
        }
    }

    function updateJdMeta(textareaId, countId, clearBtnId) {
        const ta = $(textareaId);
        const countEl = $(countId);
        const clearBtn = clearBtnId ? $(clearBtnId) : null;
        if (!ta || !countEl) return;
        const words = countWords(ta.value);
        countEl.textContent = `${words} ${words === 1 ? 'word' : 'words'}`;
        if (clearBtn) clearBtn.hidden = !ta.value.trim();
    }

    function handleCandidateFiles(files) {
        const file = files[0];
        if (!file) return;
        setFormError('candidate-form-error', '');
        if (!isPdfFile(file)) {
            setFormError('candidate-form-error', 'Please select a valid PDF file (.pdf).');
            return;
        }
        if (file.size > MAX_UPLOAD_BYTES) {
            setFormError('candidate-form-error', `File is ${formatBytes(file.size)}. Maximum allowed size is 10 MB.`);
            return;
        }
        state.candidateFile = file;
        $('candidate-file-name').textContent = file.name;
        $('candidate-file-size').textContent = formatBytes(file.size);
        $('candidate-upload-content').hidden = true;
        $('candidate-file-info').hidden = false;
    }

    function resetCandidateFile() {
        state.candidateFile = null;
        state.candidateReport = null;
        $('candidate-file-input').value = '';
        $('candidate-file-info').hidden = true;
        $('candidate-upload-content').hidden = false;
        $('candidate-dashboard-content').hidden = true;
        $('candidate-loading-state').hidden = true;
        $('candidate-empty-state').hidden = false;
        setFormError('candidate-form-error', '');
    }

    async function runCandidateAnalysis(isDirectCheck) {
        setFormError('candidate-form-error', '');
        if (!state.candidateFile) {
            setFormError('candidate-form-error', 'Please upload a resume PDF before analyzing.');
            return;
        }

        const jdText = $('candidate-jd-input').value.trim();
        if (!isDirectCheck && !jdText) {
            setFormError('candidate-form-error', 'Paste a job description to run Match Analysis, or click "Direct ATS Check".');
            return;
        }

        $('candidate-empty-state').hidden = true;
        $('candidate-dashboard-content').hidden = true;
        $('candidate-loading-state').hidden = false;
        $('candidate-analyze-btn').disabled = true;
        $('direct-ats-btn').disabled = true;

        const formData = new FormData();
        formData.append('resume', state.candidateFile);
        if (!isDirectCheck) formData.append('job_description', jdText);

        try {
            const response = await fetch('/api/analyze', { method: 'POST', body: formData });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) {
                throw new Error(data.error || 'Could not analyze resume. Please try another PDF.');
            }

            state.candidateReport = data;
            state.activeResumeText = data.resume_text || '';
            state.activeResumeName = data.filename || state.candidateFile.name;
            state.activeJdText = isDirectCheck ? '' : jdText;

            renderCandidateResults(data);
            updateResumeContextPill();
            saveHistoryRecord({
                id: uid('hist'),
                type: 'candidate',
                title: data.filename || state.candidateFile.name,
                subtitle: data.is_direct ? 'Direct ATS Audit' : `Job Match (${data.jd_word_count} JD words)`,
                score: data.match_score,
                createdAt: new Date().toISOString(),
                payload: { ...data, resume_text: undefined },
            });
            showToast('Analysis Complete', `Scored ${Math.round(data.match_score)}% (${data.is_direct ? 'Direct ATS' : 'Job Match'}).`, 'success');
        } catch (err) {
            $('candidate-loading-state').hidden = true;
            $('candidate-empty-state').hidden = false;
            setFormError('candidate-form-error', err.message || 'Unexpected error while analyzing PDF.');
            showToast('Analysis Failed', err.message || 'Could not parse PDF.', 'error');
        } finally {
            $('candidate-analyze-btn').disabled = false;
            $('direct-ats-btn').disabled = false;
        }
    }

    function renderCandidateResults(data) {
        $('candidate-loading-state').hidden = true;
        $('candidate-empty-state').hidden = true;
        $('candidate-dashboard-content').hidden = false;

        const score = Number(data.match_score || 0);
        const tier = scoreTier(score);

        $('candidate-result-heading').textContent = data.candidate_name ? `${data.candidate_name} — Evaluation` : 'Evaluation Report';
        $('candidate-result-sub').textContent = data.filename || 'Resume PDF';

        const badge = $('candidate-score-badge');
        badge.className = `badge ${tier.badge}`;
        badge.textContent = tier.label;

        const gauge = $('candidate-gauge-fill');
        gauge.setAttribute('class', `gauge-fill ${tier.cls}`);
        const circumference = 314.16;
        requestAnimationFrame(() => {
            gauge.style.strokeDashoffset = String(circumference - (circumference * Math.min(Math.max(score, 0), 100)) / 100);
        });
        $('candidate-score-text').textContent = `${Math.round(score)}%`;
        $('candidate-score-label').textContent = data.is_direct ? 'ATS Score' : 'Match Score';

        $('stats-score-type').textContent = data.is_direct ? 'Direct ATS' : 'Job Match';
        $('stats-words-val').textContent = data.resume_word_count ?? 0;

        const jdCard = $('jd-words-card');
        const atsCard = $('ats-secondary-card');
        if (data.is_direct) {
            jdCard.hidden = true;
            atsCard.hidden = true;
        } else {
            jdCard.hidden = false;
            atsCard.hidden = false;
            $('stats-jd-words-val').textContent = data.jd_word_count ?? 0;
            $('stats-ats-val').textContent = `${data.ats_score ?? 0}/100`;
        }

        const callout = $('candidate-suggestion-box');
        callout.className = `callout ${tier.callout}`;
        if (score >= 70) {
            $('candidate-suggestion-title').textContent = 'Strong alignment';
            $('candidate-suggestion-desc').textContent = data.is_direct
                ? 'Your resume structure covers key ATS fundamentals cleanly. Review minor recommendations below before submitting.'
                : 'Great overlap with the target job description. Proofread details and consider quantifying any remaining highlights.';
        } else if (score >= 40) {
            $('candidate-suggestion-title').textContent = 'Solid base — room to improve';
            $('candidate-suggestion-desc').textContent = data.is_direct
                ? 'Core sections are present, though strengthening missing items below will make your resume more recruiter-ready.'
                : 'Incorporate relevant missing keywords naturally and quantify achievements to push your match above 70%.';
        } else {
            $('candidate-suggestion-title').textContent = 'Needs focused revision';
            $('candidate-suggestion-desc').textContent = data.is_direct
                ? 'Important standard sections or details appear to be missing. Work through the checklist and issues list below.'
                : 'Keyword overlap is currently low. Tailor your summary, skills, and experience bullets closely to the job requirements.';
        }

        // Checklist
        const checks = (data.stats && Array.isArray(data.stats.checks)) ? data.stats.checks : [];
        const checklistGrid = $('checklist-grid');
        checklistGrid.innerHTML = '';
        if (checks.length) {
            const passed = checks.filter((c) => c.passed).length;
            $('checklist-passed-count').textContent = `${passed}/${checks.length}`;
            $('accordion-checklist').hidden = false;
            checks.forEach((chk) => {
                const div = document.createElement('div');
                div.className = `check-item ${chk.passed ? 'pass' : 'miss'}`;
                div.innerHTML = `<span class="check-item-label">${escapeHtml(chk.label)}</span>` +
                    `<span class="check-item-status">${chk.passed ? '✓ ' : '• '}${escapeHtml(chk.detail)}</span>`;
                checklistGrid.appendChild(div);
            });
        } else {
            $('accordion-checklist').hidden = true;
        }

        // Issues
        const issues = Array.isArray(data.issues) ? data.issues : [];
        const issuesList = $('issues-list-container');
        issuesList.innerHTML = '';
        $('issues-count').textContent = String(issues.length);
        if (issues.length) {
            issues.forEach((iss) => {
                const li = document.createElement('li');
                li.textContent = iss;
                issuesList.appendChild(li);
            });
        } else {
            const li = document.createElement('li');
            li.className = 'issue-ok';
            li.textContent = 'No major structural issues detected.';
            issuesList.appendChild(li);
        }

        // Matching & Missing keywords (Match Mode only)
        if (data.is_direct) {
            $('accordion-matching-skills').hidden = true;
            $('accordion-missing-keywords').hidden = true;
        } else {
            $('accordion-matching-skills').hidden = false;
            $('accordion-missing-keywords').hidden = false;
            $('matching-filter-input').value = '';
            renderMatchingTags(data.matching_skills || [], '');

            const missing = data.missing_keywords || [];
            $('missing-keywords-count').textContent = String(missing.length);
            const missingWrap = $('missing-keywords-tags');
            missingWrap.innerHTML = '';
            if (missing.length) {
                missing.forEach((kw) => {
                    const span = document.createElement('span');
                    span.className = 'tag tag-missing';
                    span.textContent = kw;
                    missingWrap.appendChild(span);
                });
            } else {
                missingWrap.innerHTML = '<span class="meta-text">No missing priority keywords detected.</span>';
            }
        }

        // Top repeating terms
        const topWrap = $('wordcloud-tags');
        topWrap.innerHTML = '';
        const topKeywords = Array.isArray(data.top_keywords) ? data.top_keywords : [];
        if (topKeywords.length) {
            topKeywords.forEach((item) => {
                const span = document.createElement('span');
                span.className = 'term-chip';
                span.innerHTML = `${escapeHtml(item.word)}<strong>${Number(item.count) || 0}</strong>`;
                topWrap.appendChild(span);
            });
        } else {
            topWrap.innerHTML = '<span class="meta-text">No repeating terms available.</span>';
        }
    }

    function renderMatchingTags(skills, query) {
        const q = (query || '').trim().toLowerCase();
        const filtered = q ? skills.filter((s) => s.toLowerCase().includes(q)) : skills;
        $('matching-skills-count').textContent = String(skills.length);
        const wrap = $('matching-skills-tags');
        wrap.innerHTML = '';
        if (filtered.length) {
            filtered.forEach((sk) => {
                const span = document.createElement('span');
                span.className = 'tag tag-match';
                span.textContent = sk;
                wrap.appendChild(span);
            });
        } else {
            wrap.innerHTML = `<span class="meta-text">${skills.length ? 'No skills match your filter.' : 'No overlapping keywords detected.'}</span>`;
        }
    }

    function downloadCandidateReport() {
        const d = state.candidateReport;
        if (!d) return;
        const lines = [
            'CV-PRO SUITE — RESUME EVALUATION REPORT',
            '=======================================',
            `Candidate: ${d.candidate_name || 'N/A'}`,
            `File: ${d.filename || 'resume.pdf'}`,
            `Generated: ${new Date().toLocaleString()}`,
            `Mode: ${d.is_direct ? 'Direct ATS Audit' : 'Job Description Match'}`,
            `Score: ${Number(d.match_score).toFixed(1)}%`,
            d.is_direct ? '' : `ATS Structure Score: ${d.ats_score}/100`,
            `Resume Word Count: ${d.resume_word_count}`,
            '',
            'ISSUES & RECOMMENDATIONS:',
            ...(d.issues && d.issues.length ? d.issues.map((i) => `- ${i}`) : ['- No major structural issues detected.']),
        ];
        if (!d.is_direct) {
            lines.push(
                '',
                `MATCHING KEYWORDS (${(d.matching_skills || []).length}):`,
                (d.matching_skills || []).join(', ') || 'None',
                '',
                `MISSING KEYWORDS (${(d.missing_keywords || []).length}):`,
                (d.missing_keywords || []).join(', ') || 'None',
            );
        }
        const blob = new Blob([lines.filter((l) => l !== undefined).join('\n')], { type: 'text/plain;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `CV_PRO_Report_${Math.round(d.match_score)}.txt`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
    }

    // ----------------------------------------------------
    // Recruiter Screening
    // ----------------------------------------------------
    function handleRecruiterFiles(files) {
        setFormError('recruiter-form-error', '');
        const existingKeys = new Set(state.recruiterFiles.map((f) => `${f.name}:${f.size}`));
        let ignored = 0;

        files.forEach((file) => {
            if (!isPdfFile(file)) {
                ignored++;
                return;
            }
            const key = `${file.name}:${file.size}`;
            if (!existingKeys.has(key)) {
                existingKeys.add(key);
                state.recruiterFiles.push(file);
            }
        });

        if (ignored) {
            showToast('Non-PDF Ignored', `${ignored} file(s) skipped. PDF format only.`, 'warning');
        }
        renderRecruiterFiles();
    }

    function renderRecruiterFiles() {
        const list = state.recruiterFiles;
        if (!list.length) {
            $('recruiter-file-info').hidden = true;
            $('recruiter-upload-content').hidden = false;
            return;
        }
        $('recruiter-upload-content').hidden = true;
        $('recruiter-file-info').hidden = false;
        $('recruiter-files-count').textContent = `${list.length} ${list.length === 1 ? 'resume' : 'resumes'} selected`;

        const totalBytes = list.reduce((sum, f) => sum + f.size, 0);
        $('recruiter-files-size').textContent = `${formatBytes(totalBytes)} total`;

        const pillWrap = $('recruiter-pill-list');
        pillWrap.innerHTML = '';
        list.forEach((file, idx) => {
            const pill = document.createElement('div');
            pill.className = 'file-pill';
            const nameSpan = document.createElement('span');
            nameSpan.textContent = file.name;
            nameSpan.title = file.name;

            const rmBtn = document.createElement('button');
            rmBtn.type = 'button';
            rmBtn.textContent = '×';
            rmBtn.setAttribute('aria-label', `Remove ${file.name}`);
            rmBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                state.recruiterFiles.splice(idx, 1);
                renderRecruiterFiles();
            });

            pill.appendChild(nameSpan);
            pill.appendChild(rmBtn);
            pillWrap.appendChild(pill);
        });
    }

    async function runRecruiterRanking() {
        setFormError('recruiter-form-error', '');
        const jdText = $('recruiter-jd-input').value.trim();
        if (!jdText) {
            setFormError('recruiter-form-error', 'Please paste the target role job description.');
            return;
        }
        if (!state.recruiterFiles.length) {
            setFormError('recruiter-form-error', 'Please upload at least one candidate PDF resume.');
            return;
        }

        const totalSize = state.recruiterFiles.reduce((s, f) => s + f.size, 0);
        if (totalSize > MAX_UPLOAD_BYTES) {
            setFormError('recruiter-form-error', `Total upload size (${formatBytes(totalSize)}) exceeds the 10 MB limit.`);
            return;
        }

        $('recruiter-empty-state').hidden = true;
        $('recruiter-dashboard-content').hidden = true;
        $('recruiter-loading-state').hidden = false;
        $('recruiter-analyze-btn').disabled = true;

        const formData = new FormData();
        formData.append('job_description', jdText);
        state.recruiterFiles.forEach((f) => formData.append('resumes', f));

        try {
            const response = await fetch('/api/rank', { method: 'POST', body: formData });
            const data = await response.json().catch(() => ({}));
            if (!response.ok) {
                throw new Error(data.error || 'Could not rank resumes.');
            }

            state.recruiterBatch = data;
            renderRecruiterResults(data);
            saveHistoryRecord({
                id: uid('hist'),
                type: 'recruiter',
                title: `Screening Batch (${data.summary.processed} candidates)`,
                subtitle: `Top match: ${data.summary.top_score}% · Avg: ${data.summary.avg_score}%`,
                score: data.summary.top_score,
                createdAt: new Date().toISOString(),
                payload: data,
            });
            showToast('Ranking Complete', `Processed ${data.summary.processed} candidate(s).`, 'success');
        } catch (err) {
            $('recruiter-loading-state').hidden = true;
            $('recruiter-empty-state').hidden = false;
            setFormError('recruiter-form-error', err.message || 'Ranking failed.');
            showToast('Ranking Failed', err.message || 'Please check uploaded PDFs.', 'error');
        } finally {
            $('recruiter-analyze-btn').disabled = false;
        }
    }

    function renderRecruiterResults(data) {
        $('recruiter-loading-state').hidden = true;
        $('recruiter-empty-state').hidden = true;
        $('recruiter-dashboard-content').hidden = false;

        const sum = data.summary || {
            processed: (data.candidates || []).length,
            avg_score: 0,
            top_score: 0,
            shortlisted_count: 0,
        };
        $('recruiter-results-sub').textContent = `${sum.processed} candidate(s) ranked against ${data.job_desc_word_count || 0}-word JD`;
        $('rec-kpi-processed').textContent = String(sum.processed);
        $('rec-kpi-avg').textContent = `${sum.avg_score}%`;
        $('rec-kpi-top').textContent = `${sum.top_score}%`;
        $('rec-kpi-shortlisted').textContent = String(sum.shortlisted_count);

        const skipped = Array.isArray(data.skipped_files) ? data.skipped_files : [];
        const skippedBox = $('recruiter-skipped-box');
        const skippedList = $('recruiter-skipped-list');
        skippedList.innerHTML = '';
        if (skipped.length) {
            skippedBox.hidden = false;
            skipped.forEach((item) => {
                const li = document.createElement('li');
                li.textContent = `${item.filename}: ${item.reason}`;
                skippedList.appendChild(li);
            });
        } else {
            skippedBox.hidden = true;
        }

        renderFilteredLeaderboard();
    }

    function renderFilteredLeaderboard() {
        const batch = state.recruiterBatch;
        const tbody = $('leaderboard-rows');
        if (!tbody) return;
        tbody.innerHTML = '';

        const all = (batch && Array.isArray(batch.candidates)) ? batch.candidates : [];
        const q = ($('recruiter-search-input').value || '').trim().toLowerCase();
        const minScore = Number($('recruiter-filter-score').value || 0);
        const sortBy = $('recruiter-sort-by').value || 'score';

        let filtered = all.filter((c) => {
            if (Number(c.score) < minScore) return false;
            if (!q) return true;
            const skillHit = (c.matching_skills || []).some((s) => s.toLowerCase().includes(q));
            return (c.name || '').toLowerCase().includes(q) ||
                (c.filename || '').toLowerCase().includes(q) ||
                skillHit;
        });

        filtered = filtered.slice().sort((a, b) => {
            if (sortBy === 'ats') return (b.ats_score || 0) - (a.ats_score || 0);
            if (sortBy === 'name') return (a.name || '').localeCompare(b.name || '');
            if (sortBy === 'skills') return (b.matching_skills_count || 0) - (a.matching_skills_count || 0);
            return (b.score || 0) - (a.score || 0);
        });

        if (!filtered.length) {
            const tr = document.createElement('tr');
            const td = document.createElement('td');
            td.colSpan = 5;
            td.className = 'align-center meta-text';
            td.textContent = 'No candidates match the current search or filter.';
            tr.appendChild(td);
            tbody.appendChild(tr);
            return;
        }

        filtered.forEach((cand, idx) => {
            const tier = scoreTier(Number(cand.score));
            const tr = document.createElement('tr');
            tr.innerHTML =
                `<td><span class="rank-pill ${idx === 0 ? 'rank-1' : ''}">${idx + 1}</span></td>` +
                `<td><div class="cand-name">${escapeHtml(cand.name)}</div><div class="cand-file">${escapeHtml(cand.filename)}</div></td>` +
                `<td class="align-right"><strong>${Number(cand.score).toFixed(1)}%</strong><div class="progress-bar"><div class="progress-fill ${tier.cls}" style="width:${Math.min(Math.max(cand.score, 0), 100)}%"></div></div></td>` +
                `<td class="align-right hide-sm">${cand.ats_score ?? '—'}/100</td>` +
                `<td class="align-center"><button type="button" class="btn btn-secondary btn-sm view-cand-btn">View</button></td>`;
            tr.querySelector('.view-cand-btn').addEventListener('click', () => openCandidateModal(cand));
            tbody.appendChild(tr);
        });
    }

    function openCandidateModal(cand) {
        const tier = scoreTier(Number(cand.score));
        $('modal-candidate-name').textContent = cand.name || 'Candidate';
        $('modal-candidate-filename').textContent = cand.filename || '';
        $('modal-candidate-score').textContent = `${Number(cand.score).toFixed(1)}%`;
        const bar = $('modal-candidate-score-bar');
        bar.className = `progress-fill ${tier.cls}`;
        bar.style.width = `${Math.min(Math.max(cand.score, 0), 100)}%`;

        $('modal-candidate-ats').textContent = `${cand.ats_score ?? 0}/100`;
        $('modal-candidate-words').textContent = `${cand.word_count ?? 0}`;
        const contactParts = [];
        if (cand.has_email) contactParts.push('Email');
        if (cand.has_phone) contactParts.push('Phone');
        $('modal-candidate-contact').textContent = contactParts.length ? contactParts.join(' · ') : 'Missing';

        const skills = cand.matching_skills || [];
        $('modal-candidate-skills-count').textContent = String(cand.matching_skills_count ?? skills.length);
        const skillsWrap = $('modal-candidate-skills-tags');
        skillsWrap.innerHTML = '';
        if (skills.length) {
            skills.forEach((s) => {
                const span = document.createElement('span');
                span.className = 'tag tag-match';
                span.textContent = s;
                skillsWrap.appendChild(span);
            });
        } else {
            skillsWrap.innerHTML = '<span class="meta-text">No matched keywords found.</span>';
        }

        const missing = cand.missing_keywords || [];
        $('modal-candidate-missing-count').textContent = String(cand.missing_keywords_count ?? missing.length);
        const missingWrap = $('modal-candidate-missing-tags');
        missingWrap.innerHTML = '';
        if (missing.length) {
            missing.forEach((m) => {
                const span = document.createElement('span');
                span.className = 'tag tag-missing';
                span.textContent = m;
                missingWrap.appendChild(span);
            });
        } else {
            missingWrap.innerHTML = '<span class="meta-text">No missing keywords detected.</span>';
        }

        const issues = cand.issues || [];
        const issuesUl = $('modal-candidate-issues');
        issuesUl.innerHTML = '';
        if (issues.length) {
            $('modal-issues-section').hidden = false;
            issues.forEach((iss) => {
                const li = document.createElement('li');
                li.textContent = iss;
                issuesUl.appendChild(li);
            });
        } else {
            $('modal-issues-section').hidden = true;
        }

        $('details-modal').hidden = false;
        $('close-details-modal').focus();
    }

    function csvCell(value) {
        let str = String(value ?? '');
        if (/^[=+\-@\t\r]/.test(str)) str = `'${str}`;
        return `"${str.replace(/"/g, '""')}"`;
    }

    function exportRecruiterCsv() {
        const candidates = state.recruiterBatch && state.recruiterBatch.candidates;
        if (!candidates || !candidates.length) return;
        const rows = [
            ['Rank', 'Candidate Name', 'Filename', 'Match Score %', 'ATS Score', 'Word Count', 'Matched Skills', 'Missing Keywords'].map(csvCell).join(','),
        ];
        candidates.forEach((c, idx) => {
            rows.push([
                idx + 1,
                c.name,
                c.filename,
                Number(c.score).toFixed(2),
                c.ats_score ?? '',
                c.word_count ?? '',
                (c.matching_skills || []).join('; '),
                (c.missing_keywords || []).join('; '),
            ].map(csvCell).join(','));
        });
        const blob = new Blob([rows.join('\n')], { type: 'text/csv;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `CV_PRO_Shortlist_${new Date().toISOString().slice(0, 10)}.csv`;
        document.body.appendChild(a);
        a.click();
        a.remove();
        URL.revokeObjectURL(url);
        showToast('CSV Exported', 'Candidate shortlist downloaded.', 'success');
    }

    // ----------------------------------------------------
    // General-Purpose AI Assistant (Multi-Chat + History)
    // ----------------------------------------------------
    function initChatSessions() {
        const saved = safeStorageGet(STORAGE_KEYS.chats, []);
        state.chatSessions = Array.isArray(saved) ? saved : [];
        const activeId = safeStorageGet(STORAGE_KEYS.activeChat, null);

        if (!state.chatSessions.length) {
            createChatSession(false);
        } else {
            state.activeChatId = state.chatSessions.some((s) => s.id === activeId)
                ? activeId
                : state.chatSessions[0].id;
        }
        renderChatSessionsList();
        renderActiveChat();
    }

    function persistChats() {
        safeStorageSet(STORAGE_KEYS.chats, state.chatSessions.slice(0, 30));
        safeStorageSet(STORAGE_KEYS.activeChat, state.activeChatId);
    }

    function getActiveSession() {
        return state.chatSessions.find((s) => s.id === state.activeChatId) || null;
    }

    function createChatSession(render = true) {
        const session = {
            id: uid('chat'),
            title: 'New Chat',
            updatedAt: new Date().toISOString(),
            messages: [],
        };
        state.chatSessions.unshift(session);
        state.activeChatId = session.id;
        persistChats();
        if (render) {
            renderChatSessionsList();
            renderActiveChat();
            $('chat-sidebar').classList.remove('open');
            $('chat-user-message').focus();
        }
        return session;
    }

    function deleteChatSession(id) {
        state.chatSessions = state.chatSessions.filter((s) => s.id !== id);
        if (state.activeChatId === id) {
            if (state.chatSessions.length) {
                state.activeChatId = state.chatSessions[0].id;
            } else {
                createChatSession(false);
            }
        }
        persistChats();
        renderChatSessionsList();
        renderActiveChat();
    }

    function clearCurrentChat() {
        const session = getActiveSession();
        if (!session) return;
        session.messages = [];
        session.title = 'New Chat';
        session.updatedAt = new Date().toISOString();
        persistChats();
        renderChatSessionsList();
        renderActiveChat();
    }

    function clearAllChats() {
        state.chatSessions = [];
        createChatSession(true);
        showToast('Chats Cleared', 'All saved conversations were removed.', 'info');
    }

    function renderChatSessionsList() {
        const list = $('chat-sessions-list');
        if (!list) return;
        list.innerHTML = '';

        state.chatSessions.forEach((sess) => {
            const item = document.createElement('div');
            item.className = `session-item${sess.id === state.activeChatId ? ' active' : ''}`;
            item.setAttribute('role', 'listitem');

            const metaBtn = document.createElement('button');
            metaBtn.type = 'button';
            metaBtn.className = 'session-meta';
            metaBtn.innerHTML =
                `<div class="session-title">${escapeHtml(sess.title || 'New Chat')}</div>` +
                `<div class="session-time">${escapeHtml(formatDateTime(sess.updatedAt))}</div>`;
            metaBtn.addEventListener('click', () => {
                state.activeChatId = sess.id;
                persistChats();
                renderChatSessionsList();
                renderActiveChat();
                $('chat-sidebar').classList.remove('open');
            });

            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'session-del-btn';
            delBtn.textContent = '×';
            delBtn.setAttribute('aria-label', `Delete conversation ${sess.title}`);
            delBtn.addEventListener('click', (e) => {
                e.stopPropagation();
                deleteChatSession(sess.id);
            });

            item.appendChild(metaBtn);
            item.appendChild(delBtn);
            list.appendChild(item);
        });
    }

    function updateResumeContextPill() {
        const toggle = $('resume-context-toggle');
        const wrap = $('resume-context-toggle-wrap');
        const label = $('resume-context-label');
        const hasResume = Boolean(state.activeResumeText);
        const on = toggle.checked && hasResume;

        wrap.classList.toggle('active', on);
        if (!hasResume) {
            label.textContent = 'Resume context: None loaded';
        } else if (toggle.checked) {
            const shortName = state.activeResumeName.length > 20
                ? state.activeResumeName.slice(0, 18) + '…'
                : state.activeResumeName;
            label.textContent = `Resume: ${shortName}`;
        } else {
            label.textContent = 'Resume context: Off';
        }
    }

    function renderActiveChat() {
        const container = $('chat-messages');
        const suggestionsEl = $('chat-suggestions');
        const session = getActiveSession();
        container.innerHTML = '';
        suggestionsEl.innerHTML = '';

        if (!session || !session.messages.length) {
            const starters = [
                { cat: 'General', text: 'What is the difference between SQL and NoSQL?' },
                { cat: 'Math', text: 'Calculate 18% of 4500' },
                { cat: 'Career', text: 'Give me interview prep tips using the STAR method' },
                state.activeResumeText
                    ? { cat: 'Your Resume', text: 'What are the main issues with my resume?' }
                    : { cat: 'Writing', text: 'Give me a short follow-up email template after applying' },
            ];

            const welcome = document.createElement('div');
            welcome.className = 'chat-welcome';
            welcome.innerHTML =
                `<div class="chat-welcome-icon" aria-hidden="true">` +
                `<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">` +
                `<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg></div>` +
                `<h2>Ask me anything</h2>` +
                `<p>I can help with general questions, tech concepts, math, writing, career prep, and your uploaded resume.</p>` +
                `<div class="starter-grid"></div>`;

            const grid = welcome.querySelector('.starter-grid');
            starters.forEach((st) => {
                const btn = document.createElement('button');
                btn.type = 'button';
                btn.className = 'starter-card';
                btn.innerHTML = `<span class="starter-cat">${escapeHtml(st.cat)}</span><span class="starter-text">${escapeHtml(st.text)}</span>`;
                btn.addEventListener('click', () => sendChatMessage(st.text));
                grid.appendChild(btn);
            });
            container.appendChild(welcome);
            return;
        }

        session.messages.forEach((msg) => {
            container.appendChild(buildMessageRow(msg));
        });

        const last = session.messages[session.messages.length - 1];
        if (last && last.role === 'assistant' && Array.isArray(last.suggestions) && last.suggestions.length) {
            renderSuggestionChips(last.suggestions);
        }
        scrollChatToBottom();
    }

    function buildMessageRow(msg) {
        const row = document.createElement('div');
        row.className = `msg-row ${msg.role}${msg.isError ? ' error' : ''}`;

        const avatar = document.createElement('div');
        avatar.className = 'msg-avatar';
        avatar.setAttribute('aria-hidden', 'true');
        avatar.textContent = msg.role === 'user' ? 'You' : 'AI';

        const body = document.createElement('div');
        body.className = 'msg-body';

        const meta = document.createElement('div');
        meta.className = 'msg-meta';
        const roleLabel = msg.role === 'user' ? 'You' : (msg.providerLabel || 'CV-PRO Assistant');
        meta.innerHTML = `<span>${escapeHtml(roleLabel)}</span><span>${escapeHtml(formatTime(msg.timestamp))}</span>`;

        const bubble = document.createElement('div');
        bubble.className = 'msg-bubble';
        if (msg.role === 'user') {
            bubble.textContent = msg.content;
        } else {
            bubble.innerHTML = renderSafeMarkdown(msg.content);
            bubble.querySelectorAll('.copy-code-btn').forEach((btn) => {
                btn.addEventListener('click', () => {
                    const codeEl = btn.closest('.code-block-wrap').querySelector('code');
                    copyText(codeEl ? codeEl.textContent : '', 'Code Copied');
                });
            });
        }

        body.appendChild(meta);
        body.appendChild(bubble);

        if (msg.isError && msg.retryText) {
            const actions = document.createElement('div');
            actions.className = 'msg-actions';
            const retryBtn = document.createElement('button');
            retryBtn.type = 'button';
            retryBtn.className = 'btn btn-secondary btn-sm';
            retryBtn.textContent = 'Retry';
            retryBtn.addEventListener('click', () => sendChatMessage(msg.retryText));
            actions.appendChild(retryBtn);
            body.appendChild(actions);
        }

        row.appendChild(avatar);
        row.appendChild(body);
        return row;
    }

    function renderSuggestionChips(items) {
        const wrap = $('chat-suggestions');
        wrap.innerHTML = '';
        items.slice(0, 4).forEach((text) => {
            const btn = document.createElement('button');
            btn.type = 'button';
            btn.className = 'suggestion-chip';
            btn.textContent = text;
            btn.addEventListener('click', () => sendChatMessage(text));
            wrap.appendChild(btn);
        });
    }

    function scrollChatToBottom() {
        const el = $('chat-messages');
        if (el) el.scrollTop = el.scrollHeight;
    }

    function autoResizeTextarea(el) {
        el.style.height = 'auto';
        el.style.height = `${Math.min(el.scrollHeight, 150)}px`;
    }

    async function sendChatMessage(overrideText) {
        if (state.isChatSending) return;
        const input = $('chat-user-message');
        const text = (overrideText !== undefined ? overrideText : input.value).trim();
        if (!text) return;

        const session = getActiveSession() || createChatSession(false);
        const includeResume = $('resume-context-toggle').checked;

        // Capture prior history before pushing current message
        const historyPayload = session.messages
            .filter((m) => !m.isError && (m.role === 'user' || m.role === 'assistant'))
            .slice(-12)
            .map((m) => ({ role: m.role, content: m.content }));

        session.messages.push({
            role: 'user',
            content: text,
            timestamp: new Date().toISOString(),
        });
        if (session.title === 'New Chat') {
            session.title = text.length > 36 ? `${text.slice(0, 36)}…` : text;
        }
        session.updatedAt = new Date().toISOString();
        persistChats();

        if (overrideText === undefined) {
            input.value = '';
            autoResizeTextarea(input);
        }

        renderChatSessionsList();
        renderActiveChat();

        // Append typing indicator
        const container = $('chat-messages');
        const typingRow = document.createElement('div');
        typingRow.className = 'msg-row assistant';
        typingRow.id = 'typing-indicator-row';
        typingRow.innerHTML =
            `<div class="msg-avatar" aria-hidden="true">AI</div>` +
            `<div class="msg-body"><div class="msg-bubble"><div class="typing-dots" aria-label="Assistant is typing"><span></span><span></span><span></span></div></div></div>`;
        container.appendChild(typingRow);
        $('chat-suggestions').innerHTML = '';
        scrollChatToBottom();

        state.isChatSending = true;
        $('chat-send-btn').disabled = true;

        try {
            const response = await fetch('/api/chat', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({
                    message: text,
                    history: historyPayload,
                    resume_text: includeResume ? state.activeResumeText : '',
                    job_description: includeResume ? state.activeJdText : '',
                    include_resume_context: includeResume,
                }),
            });

            const data = await response.json().catch(() => ({}));
            typingRow.remove();

            if (!response.ok) {
                throw new Error(data.error || 'Could not reach the assistant.');
            }

            session.messages.push({
                role: 'assistant',
                content: data.reply || 'No response received.',
                providerLabel: data.provider_label || 'CV-PRO Assistant',
                suggestions: Array.isArray(data.suggestions) ? data.suggestions : [],
                timestamp: new Date().toISOString(),
            });
            session.updatedAt = new Date().toISOString();
            persistChats();
            renderChatSessionsList();
            renderActiveChat();
        } catch (err) {
            typingRow.remove();
            session.messages.push({
                role: 'assistant',
                content: err.message || 'Sorry, something went wrong while sending your message.',
                isError: true,
                retryText: text,
                timestamp: new Date().toISOString(),
            });
            persistChats();
            renderActiveChat();
            showToast('Chat Error', err.message || 'Request failed.', 'error');
        } finally {
            state.isChatSending = false;
            $('chat-send-btn').disabled = false;
        }
    }

    // ----------------------------------------------------
    // History View
    // ----------------------------------------------------
    function loadHistory() {
        const saved = safeStorageGet(STORAGE_KEYS.history, []);
        state.history = Array.isArray(saved) ? saved : [];
    }

    function saveHistoryRecord(record) {
        state.history.unshift(record);
        state.history = state.history.slice(0, 30);
        safeStorageSet(STORAGE_KEYS.history, state.history);
    }

    function renderHistory() {
        const wrap = $('history-list-container');
        if (!wrap) return;
        const q = ($('history-search-input').value || '').trim().toLowerCase();
        const typeFilter = $('history-type-filter').value || 'all';

        const filtered = state.history.filter((item) => {
            if (typeFilter !== 'all' && item.type !== typeFilter) return false;
            if (!q) return true;
            return (item.title || '').toLowerCase().includes(q) ||
                (item.subtitle || '').toLowerCase().includes(q);
        });

        wrap.innerHTML = '';
        if (!filtered.length) {
            wrap.innerHTML =
                `<div class="state-box">` +
                `<h2 class="state-title">No history yet</h2>` +
                `<p class="state-text">Completed resume analyses and recruiter screening batches will appear here for quick access.</p>` +
                `</div>`;
            return;
        }

        filtered.forEach((item) => {
            const tier = scoreTier(Number(item.score || 0));
            const row = document.createElement('div');
            row.className = 'history-item';

            const main = document.createElement('div');
            main.className = 'history-main';
            main.innerHTML =
                `<div class="history-title-row">` +
                    `<span class="history-title">${escapeHtml(item.title)}</span>` +
                    `<span class="badge ${item.type === 'recruiter' ? 'badge-neutral' : tier.badge}">${item.type === 'recruiter' ? 'Recruiter Batch' : `${Math.round(item.score || 0)}%`}</span>` +
                `</div>` +
                `<div class="history-meta">${escapeHtml(item.subtitle || '')} · ${escapeHtml(formatDateTime(item.createdAt))}</div>`;

            const actions = document.createElement('div');
            actions.className = 'history-actions';

            const openBtn = document.createElement('button');
            openBtn.type = 'button';
            openBtn.className = 'btn btn-secondary btn-sm';
            openBtn.textContent = 'Open';
            openBtn.addEventListener('click', () => {
                if (item.type === 'candidate' && item.payload) {
                    state.candidateReport = item.payload;
                    renderCandidateResults(item.payload);
                    navigateTo('candidate');
                } else if (item.type === 'recruiter' && item.payload) {
                    state.recruiterBatch = item.payload;
                    renderRecruiterResults(item.payload);
                    navigateTo('recruiter');
                }
            });

            const delBtn = document.createElement('button');
            delBtn.type = 'button';
            delBtn.className = 'btn btn-ghost btn-sm danger-text';
            delBtn.textContent = 'Delete';
            delBtn.addEventListener('click', () => {
                state.history = state.history.filter((h) => h.id !== item.id);
                safeStorageSet(STORAGE_KEYS.history, state.history);
                renderHistory();
            });

            actions.appendChild(openBtn);
            actions.appendChild(delBtn);
            row.appendChild(main);
            row.appendChild(actions);
            wrap.appendChild(row);
        });
    }

    // ----------------------------------------------------
    // Event Binding & Boot
    // ----------------------------------------------------
    function bindEvents() {
        // Navigation links (header, footer, CTA buttons)
        document.querySelectorAll('[data-nav]').forEach((btn) => {
            btn.addEventListener('click', () => navigateTo(btn.dataset.nav));
        });

        // Mobile header nav toggle
        $('mobile-menu-btn').addEventListener('click', () => {
            const nav = $('primary-nav');
            const isOpen = nav.classList.toggle('open');
            $('mobile-menu-btn').setAttribute('aria-expanded', String(isOpen));
        });

        // Theme toggles
        $('theme-toggle-btn').addEventListener('click', () => {
            const current = document.documentElement.getAttribute('data-theme');
            applyTheme(current === 'light' ? 'dark' : 'light');
        });
        document.querySelectorAll('[data-set-theme]').forEach((btn) => {
            btn.addEventListener('click', () => applyTheme(btn.dataset.setTheme));
        });

        // Settings modal
        const openSettings = () => {
            loadAiStatus();
            $('settings-modal').hidden = false;
            $('close-settings-modal').focus();
        };
        const closeSettings = () => { $('settings-modal').hidden = true; };
        $('settings-open-btn').addEventListener('click', openSettings);
        $('header-ai-status').addEventListener('click', openSettings);
        $('banner-setup-btn').addEventListener('click', openSettings);
        $('close-settings-modal').addEventListener('click', closeSettings);
        $('settings-done-btn').addEventListener('click', closeSettings);
        $('settings-modal').addEventListener('click', (e) => {
            if (e.target === $('settings-modal')) closeSettings();
        });
        $('settings-clear-chats').addEventListener('click', clearAllChats);
        $('settings-clear-history').addEventListener('click', () => {
            state.history = [];
            safeStorageSet(STORAGE_KEYS.history, []);
            renderHistory();
            showToast('History Cleared', 'All saved analysis records were deleted.', 'info');
        });

        // Details modal close
        const closeDetails = () => { $('details-modal').hidden = true; };
        $('close-details-modal').addEventListener('click', closeDetails);
        $('modal-close-footer-btn').addEventListener('click', closeDetails);
        $('details-modal').addEventListener('click', (e) => {
            if (e.target === $('details-modal')) closeDetails();
        });

        // Escape closes open modals & drawers
        document.addEventListener('keydown', (e) => {
            if (e.key === 'Escape') {
                $('details-modal').hidden = true;
                $('settings-modal').hidden = true;
                $('primary-nav').classList.remove('open');
                $('mobile-menu-btn').setAttribute('aria-expanded', 'false');
                $('chat-sidebar').classList.remove('open');
            }
        });

        // Candidate view
        setupDropzone($('candidate-drop-zone'), $('candidate-file-input'), handleCandidateFiles);
        $('candidate-remove-file').addEventListener('click', (e) => {
            e.stopPropagation();
            resetCandidateFile();
        });
        $('candidate-jd-input').addEventListener('input', () => {
            updateJdMeta('candidate-jd-input', 'candidate-jd-count', 'candidate-clear-jd-btn');
        });
        $('candidate-clear-jd-btn').addEventListener('click', () => {
            $('candidate-jd-input').value = '';
            updateJdMeta('candidate-jd-input', 'candidate-jd-count', 'candidate-clear-jd-btn');
        });
        $('candidate-sample-jd-btn').addEventListener('click', () => {
            $('candidate-jd-input').value = SAMPLE_JD;
            updateJdMeta('candidate-jd-input', 'candidate-jd-count', 'candidate-clear-jd-btn');
            showToast('Sample Loaded', 'Sample job description added.', 'info');
        });
        $('candidate-form').addEventListener('submit', (e) => {
            e.preventDefault();
            runCandidateAnalysis(false);
        });
        $('direct-ats-btn').addEventListener('click', () => runCandidateAnalysis(true));
        $('candidate-download-btn').addEventListener('click', downloadCandidateReport);
        $('candidate-ask-ai-btn').addEventListener('click', () => {
            $('resume-context-toggle').checked = true;
            updateResumeContextPill();
            navigateTo('assistant');
            sendChatMessage('What are the main issues with my resume and how can I improve it?');
        });

        // Accordions
        document.querySelectorAll('.accordion-trigger').forEach((trigger) => {
            trigger.addEventListener('click', () => {
                const expanded = trigger.getAttribute('aria-expanded') === 'true';
                trigger.setAttribute('aria-expanded', String(!expanded));
                const panel = $(trigger.getAttribute('aria-controls'));
                if (panel) panel.hidden = expanded;
            });
        });

        // Keyword filter & copy buttons
        $('matching-filter-input').addEventListener('input', (e) => {
            if (state.candidateReport) {
                renderMatchingTags(state.candidateReport.matching_skills || [], e.target.value);
            }
        });
        $('copy-matching-btn').addEventListener('click', () => {
            if (state.candidateReport) copyText((state.candidateReport.matching_skills || []).join(', '), 'Skills Copied');
        });
        $('copy-missing-btn').addEventListener('click', () => {
            if (state.candidateReport) copyText((state.candidateReport.missing_keywords || []).join(', '), 'Keywords Copied');
        });

        // Recruiter view
        setupDropzone($('recruiter-drop-zone'), $('recruiter-file-input'), handleRecruiterFiles);
        $('recruiter-remove-files').addEventListener('click', (e) => {
            e.stopPropagation();
            state.recruiterFiles = [];
            renderRecruiterFiles();
        });
        $('recruiter-jd-input').addEventListener('input', () => {
            updateJdMeta('recruiter-jd-input', 'recruiter-jd-count', null);
        });
        $('recruiter-sample-jd-btn').addEventListener('click', () => {
            $('recruiter-jd-input').value = SAMPLE_JD;
            updateJdMeta('recruiter-jd-input', 'recruiter-jd-count', null);
            showToast('Sample Loaded', 'Sample job description added.', 'info');
        });
        $('recruiter-form').addEventListener('submit', (e) => {
            e.preventDefault();
            runRecruiterRanking();
        });
        $('recruiter-search-input').addEventListener('input', renderFilteredLeaderboard);
        $('recruiter-filter-score').addEventListener('change', renderFilteredLeaderboard);
        $('recruiter-sort-by').addEventListener('change', renderFilteredLeaderboard);
        $('export-csv-btn').addEventListener('click', exportRecruiterCsv);

        // AI Assistant events
        $('new-chat-btn').addEventListener('click', () => createChatSession(true));
        $('clear-current-chat-btn').addEventListener('click', clearCurrentChat);
        $('clear-all-chats-btn').addEventListener('click', clearAllChats);
        $('chat-sidebar-toggle').addEventListener('click', () => $('chat-sidebar').classList.add('open'));
        $('chat-sidebar-close').addEventListener('click', () => $('chat-sidebar').classList.remove('open'));
        $('resume-context-toggle').addEventListener('change', updateResumeContextPill);

        const chatInput = $('chat-user-message');
        chatInput.addEventListener('input', () => autoResizeTextarea(chatInput));
        chatInput.addEventListener('keydown', (e) => {
            if (e.key === 'Enter' && !e.shiftKey) {
                e.preventDefault();
                sendChatMessage();
            }
        });
        $('chat-input-form').addEventListener('submit', (e) => {
            e.preventDefault();
            sendChatMessage();
        });

        // History filters
        $('history-search-input').addEventListener('input', renderHistory);
        $('history-type-filter').addEventListener('change', renderHistory);
        $('clear-history-btn').addEventListener('click', () => {
            state.history = [];
            safeStorageSet(STORAGE_KEYS.history, []);
            renderHistory();
            showToast('History Cleared', 'All saved analysis records were deleted.', 'info');
        });
    }

    document.addEventListener('DOMContentLoaded', () => {
        applyTheme(safeStorageGet(STORAGE_KEYS.theme, 'dark'));
        loadHistory();
        initChatSessions();
        bindEvents();
        loadAiStatus();

        const hash = (window.location.hash || '').replace('#', '').toLowerCase();
        if (['candidate', 'recruiter', 'assistant', 'history'].includes(hash)) {
            navigateTo(hash);
        }
    });
})();
