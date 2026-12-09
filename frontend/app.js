const input=document.querySelector('#audio-file');
const form=document.querySelector('#upload-form');
const drop=document.querySelector('#dropzone');
const button=document.querySelector('#analyze-button');
const statusBox=document.querySelector('#model-status');
const result=document.querySelector('#result');
let modelReady=false,selected=null;

function setStatus(ready,text,detail){
  modelReady=ready; statusBox.className=`status-banner ${ready?'ready':'pending'}`;
  statusBox.querySelector('.status-icon').textContent=ready?'✓':'!';
  statusBox.querySelector('strong').textContent=text;
  statusBox.querySelector('small').textContent=detail;
  drop.classList.toggle('locked',!ready); button.disabled=!ready||!selected;
}
fetch('/api/status').then(r=>r.json()).then(s=>{
  document.querySelector('#device-label').textContent=s.device.toUpperCase();
  if(s.model_ready) setStatus(true,'Model ready for screening',`${s.model_name} · ${s.device} · ${s.provenance}`);
  else setStatus(false,'Training checkpoint required','No authorized benchmark checkpoint is installed. See the training steps in README.md.');
}).catch(()=>setStatus(false,'Backend unavailable','Start the local server to use this workspace.'));

function pick(file){
  if(!file)return;
  if(!/\.(wav|flac)$/i.test(file.name)){setStatus(modelReady,'Unsupported file type','Choose a WAV or FLAC recording.');return;}
  selected=file;
  document.querySelector('#file-title').textContent=file.name;
  document.querySelector('#file-subtitle').textContent='Ready for local analysis';
  document.querySelector('#selected-name').textContent=file.name;
  document.querySelector('#selected-size').textContent=`${(file.size/1048576).toFixed(1)} MB`;
  document.querySelector('#selected-file').hidden=false;
  button.disabled=!modelReady;
}
input.addEventListener('change',()=>pick(input.files[0]));
document.querySelector('#remove-file').addEventListener('click',()=>{
  selected=null;input.value='';document.querySelector('#selected-file').hidden=true;
  document.querySelector('#file-title').textContent='Drop an audio file here';
  document.querySelector('#file-subtitle').innerHTML='or <span>browse files</span> from your device';button.disabled=true;
});
for(const e of ['dragenter','dragover'])drop.addEventListener(e,event=>{event.preventDefault();if(modelReady)drop.classList.add('dragover')});
for(const e of ['dragleave','drop'])drop.addEventListener(e,event=>{event.preventDefault();drop.classList.remove('dragover')});
drop.addEventListener('drop',e=>{if(modelReady)pick(e.dataTransfer.files[0])});

function render(data){
  result.hidden=false;
  const labels={likely_bonafide:'Likely bona fide',likely_spoof:'Likely spoof',review:'Human review recommended',insufficient_evidence:'Insufficient evidence'};
  const score=typeof data.score_bonafide==='number'?Math.round(data.score_bonafide*100):null;
  const warnings=(data.quality?.warnings||[]).map(x=>`<li>${escapeHtml(x)}</li>`).join('');
  result.innerHTML=`<div class="result-head"><div><div class="result-label">03 / SCREENING RESULT</div><h3>${labels[data.status]||'Analysis unavailable'}</h3></div><div class="result-label">${escapeHtml(data.model||'')}</div></div>${score===null?'':`<div class="score-wrap"><div class="score-number">${score}<span style="font-size:15px">%</span></div><div class="score-copy"><strong>Bona fide support score · uncalibrated</strong><p>This is a model score, not a probability. Higher values indicate stronger support for bona fide speech within the model's training conditions.</p><div class="meter"><i style="width:${score}%"></i></div><div class="meter-caption"><span>SPOOF</span><span>BONA FIDE</span></div></div></div>`}${warnings?`<ul class="result-warning">${warnings}</ul>`:''}<div class="result-detail"><span>DURATION ${data.quality?.duration_seconds??'—'}s</span><span>SEGMENTS ${data.segments?.length??0}</span><span>DEVICE ${escapeHtml(data.device||'—')}</span></div><p class="result-warning">${escapeHtml(data.notice||'The output is a screening aid and does not establish authenticity.')}</p>`;
}
function escapeHtml(s){return String(s).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]))}
form.addEventListener('submit',async e=>{
  e.preventDefault();if(!selected||!modelReady)return;
  button.disabled=true;button.querySelector('span:first-child').textContent='Analyzing…';
  const body=new FormData();body.append('file',selected);
  try{
    const response=await fetch('/api/analyze',{method:'POST',body});
    const raw=await response.text();
    let data;
    try{data=JSON.parse(raw)}catch{
      const detail=raw.trim().slice(0,240);
      throw new Error(response.ok?'The server returned an unreadable response.':`Server error (${response.status})${detail?`: ${detail}`:''}`);
    }
    if(!response.ok)throw new Error(data.detail||`Analysis failed (${response.status})`);
    render(data)
  }
  catch(err){render({status:'error',notice:err.message})}
  finally{button.querySelector('span:first-child').textContent='Analyze audio';button.disabled=!modelReady||!selected}
});
