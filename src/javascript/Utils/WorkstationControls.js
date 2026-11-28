export default class WorkstationControls
{
    constructor(experience, elements, legend)
    {
        this.experience = experience
        this.elements = elements
        this.legend = legend
        this.listeners = { signal: experience.abort.signal }
        this.setupMenus()
        this.setupViewport()
    }

    listen(element, event, listener)
    {
        element.addEventListener(event, listener, this.listeners)
    }

    setupMenus()
    {
        const bar = this.elements['menu-bar']
        const menus = Array.from(bar.querySelectorAll('details'))
        for (const [index, menu] of menus.entries())
        {
            const summary = menu.querySelector('summary')
            this.listen(menu, 'click', event => {
                if (!event.target.closest('button')) return
                if (menu.contains(document.activeElement)) summary.focus()
                menu.open = false
            })
            this.listen(menu, 'focusout', event => {
                if (event.relatedTarget && !menu.contains(event.relatedTarget)) menu.open = false
            })
            this.listen(menu, 'keydown', event => {
                const { key } = event
                if (key === 'Escape' && menu.open)
                {
                    event.preventDefault()
                    menu.open = false
                    summary.focus()
                }
                else if (key === 'ArrowLeft' || key === 'ArrowRight')
                {
                    event.preventDefault()
                    const step = key === 'ArrowRight' ? 1 : -1
                    const next = menus[(index + step + menus.length) % menus.length]
                    const open = menu.open
                    menu.open = false
                    next.querySelector('summary').focus()
                    next.open = open
                }
                else if (['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(key))
                {
                    const buttons = Array.from(menu.querySelectorAll('button:not(:disabled)'))
                    if (!buttons.length) return
                    event.preventDefault()
                    menu.open = true
                    const active = buttons.indexOf(document.activeElement)
                    const last = buttons.length - 1
                    const next = { ArrowDown: (active + 1) % buttons.length,
                        ArrowUp: active <= 0 ? last : active - 1, Home: 0, End: last }
                    buttons[next[key]].focus()
                }
            })
        }
        this.listen(document, 'pointerdown', event => {
            for (const menu of menus)
                if (!menu.contains(event.target)) menu.open = false
        })

        for (const button of bar.querySelectorAll('[data-dialog]'))
        {
            this.listen(button, 'click', () => {
                button.closest('details').querySelector('summary').focus()
                this.elements[button.dataset.dialog].showModal()
            })
        }
        const panelButtons = Array.from(bar.querySelectorAll('[data-control-panel]'))
        for (const button of panelButtons)
        {
            this.listen(button, 'click', () => {
                for (const item of panelButtons)
                {
                    const active = item === button
                    item.setAttribute('aria-current', String(active))
                    this.elements[item.dataset.controlPanel].hidden = !active
                }
                this.elements[button.dataset.controlPanel].querySelector('h2').focus()
            })
        }

        const themeButtons = Array.from(bar.querySelectorAll('[data-theme]'))
        const setTheme = theme => {
            const root = document.documentElement
            root.dataset.theme = theme
            for (const button of themeButtons) button.setAttribute('aria-pressed', String(button.dataset.theme === theme))
            document.querySelector('meta[name="theme-color"]').content = getComputedStyle(root).getPropertyValue('--titlebar').trim()
            this.experience.invalidate()
        }
        const storageKey = 'mipviewer-theme'
        let theme = 'light'
        try { if (localStorage.getItem(storageKey) === 'dark') theme = 'dark' }
        catch { /* The default still applies. */ }
        setTheme(theme)
        for (const button of themeButtons)
        {
            this.listen(button, 'click', () => {
                setTheme(button.dataset.theme)
                try { localStorage.setItem(storageKey, button.dataset.theme) }
                catch { /* The current theme still applies. */ }
            })
        }
    }

    setupViewport()
    {
        const { viewport, 'fullscreen-toggle': fullscreen } = this.elements
        const sync = () => {
            const expanded = document.fullscreenElement === viewport || viewport.classList.contains('viewport-expanded')
            const label = expanded ? 'Exit fullscreen' : 'Enter fullscreen'
            fullscreen.firstElementChild.textContent = expanded ? '×' : '⛶'
            fullscreen.setAttribute('aria-label', label)
            fullscreen.title = label
            this.experience.sizes.updateSize()
        }
        const expand = active => {
            viewport.classList.toggle('viewport-expanded', active)
            sync()
        }
        this.listen(fullscreen, 'click', async () => {
            if (viewport.classList.contains('viewport-expanded')) expand(false)
            else if (document.fullscreenElement === viewport) await document.exitFullscreen()
            else
            {
                try { await viewport.requestFullscreen() }
                catch { expand(true) }
            }
        })
        this.listen(document, 'fullscreenchange', sync)
        this.listen(document, 'keydown', event => {
            if (event.defaultPrevented || event.key !== 'Escape' || !viewport.classList.contains('viewport-expanded')) return
            event.preventDefault()
            expand(false)
            fullscreen.focus()
        })
        this.listen(this.elements['capture-view'], 'click', () => this.captureViewport())
    }

    captureViewport()
    {
        const { experience, elements } = this
        const error = elements['capture-error']
        error.hidden = true
        const fail = () => {
            error.textContent = 'Could not capture the viewport PNG.'
            error.hidden = false
        }
        try
        {
            if (experience.context.isContextLost()) return fail()
            experience.renderForCapture()
            const { canvas } = experience
            const output = document.createElement('canvas')
            output.width = canvas.width
            output.height = canvas.height
            const context = output.getContext('2d')
            if (!context) return fail()
            context.drawImage(canvas, 0, 0)
            const viewport = canvas.getBoundingClientRect()
            context.scale(output.width / viewport.width, output.height / viewport.height)
            for (const id of ['orientation-cube', 'ray-group-cube'])
            {
                const cube = elements[id]
                if (cube.hidden) continue
                const rect = cube.getBoundingClientRect()
                context.save()
                context.globalAlpha = Number(getComputedStyle(cube).opacity)
                context.drawImage(cube, rect.left - viewport.left, rect.top - viewport.top, rect.width, rect.height)
                context.restore()
            }
            this.legend.drawTo(context, viewport)
            output.toBlob(blob => {
                if (!blob) return fail()
                const link = document.createElement('a')
                link.href = URL.createObjectURL(blob)
                link.download = 'mip-projection.png'
                link.click()
                setTimeout(() => URL.revokeObjectURL(link.href), 1000)
            }, 'image/png')
        }
        catch
        {
            fail()
        }
    }
}
