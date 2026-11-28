const head = `${import.meta.env.BASE_URL}nifti/head/`

export default {
    preview: { path: `${head}CTA-Head-and-Neck-preview.nii.gz`, scale: 1, label: 'Preview' },
    detail: { path: `${head}CTA-Head-and-Neck.nii.gz`, label: 'High detail' },
}
