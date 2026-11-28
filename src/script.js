import { setTensorflow } from './javascript/tensorflow'
import Experience from './javascript/Experience'

async function start()
{
    try
    {
        const canvas = document.querySelector('canvas.webgl')
        const context = canvas.getContext('webgl2')
        if (!context) throw new Error('Enable WebGL2 in a browser with hardware acceleration.')

        await setTensorflow()
        const viewer = new Experience(canvas, context)
        await viewer.loadDemo('preview')
    }
    catch (error)
    {
        console.error(error)
        document.querySelector('#load-title').textContent = 'Viewer could not start'
        document.querySelector('#load-message').textContent = error.message
        document.querySelector('#load-progress').hidden = true
        document.querySelector('#viewer-state').textContent = 'WebGL2 unavailable'
        document.querySelector('#status-dot').dataset.state = 'error'
    }
}

start()
