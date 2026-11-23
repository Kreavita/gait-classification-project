'use strict';
const $=id=>document.getElementById(id);
const api='api/'; // relative URLs also support Coder path-based port forwarding
let catalog, mode='frames', limit=48, selected=null, detail=null, playing=false, playEpoch=0, generation=0, abort=null, urls=[];
const filters=['environment','condition','representation','person','prepared'];
const text=(tag,value,cls)=>{const e=document.createElement(tag);e.textContent=value;if(cls)e.className=cls;return e;};
async function json(url,signal){const r=await fetch(url,{signal});const v=await r.json();if(!r.ok)throw Error(v.error||r.statusText);return v;}
function stop(){playEpoch++;playing=false;$('play').textContent='▶ Abspielen';generation++;if(abort)abort.abort();}
function stopVideo(){$('video').pause();$('video').removeAttribute('src');$('video').load();$('videoPreview').removeAttribute('src');$('videoPreview').hidden=true;}
function close(){stop();stopVideo();$('viewer').close();urls.forEach(URL.revokeObjectURL);urls=[];}
function records(){const search=$('search').value.toLocaleLowerCase();return (mode==='frames'?catalog.recordings:catalog.videos).filter(r=>
 (!search||(r.label+' '+(r.person_id||'')).toLocaleLowerCase().includes(search))&&
 (!$('environment').value||r.environment===$('environment').value)&&(!$('condition').value||r.condition===$('condition').value)&&
 (mode==='videos'||((!$('representation').value||r.representation===$('representation').value)&&
 (!$('person').value||r.person_id===$('person').value)&&(!$('prepared').value||r.status===$('prepared').value))));}
function render(){const rows=records();$('gallery').replaceChildren();$('title').textContent=mode==='frames'?'Aufnahmen erkunden':'Originalvideos';$('count').textContent=`${rows.length} Aufnahmen · ${Math.min(limit,rows.length)} angezeigt`;
 for(const r of rows.slice(0,limit)){const card=document.createElement('button');card.className='card';card.setAttribute('aria-label',r.label);
 if(mode==='frames'){const img=document.createElement('img');img.loading='lazy';img.alt='Vorschau '+r.sequence_id;img.src=`${api}frames/${r.sequence_id}?position=${Math.floor(r.num_frames/2)}&stage=raw&preset=fast`;card.append(img);}else card.append(text('div','▷','videoTile'));
 const body=document.createElement('div');body.className='cardbody';body.append(text('span',r.label,'cardtitle'));const tags=document.createElement('div');tags.className='tags';for(const v of [r.environment,r.condition,r.representation,r.status].filter(Boolean))tags.append(text('span',v,'tag'+(v==='prepared'?' ok':'')));body.append(tags);
 if(mode==='frames')body.append(text('span',`${r.num_frames} Frames · ${r.prepared_frames} im Cache`,'small'));card.append(body);card.onclick=()=>openRecord(r);$('gallery').append(card);}
 $('more').hidden=rows.length<=limit;for(const id of ['representation','person','prepared'])$(id).disabled=mode==='videos';$('framesTab').classList.toggle('active',mode==='frames');$('videosTab').classList.toggle('active',mode==='videos');}
function drawTimeline(){const c=$('timeline');c.width=1000;const ctx=c.getContext('2d');const kept=new Set(detail.cached_indices), masks=new Set(detail.mask_indices);detail.indices.forEach((i,n)=>{ctx.fillStyle=!kept.has(i)?'#586575':masks.has(i)?'#64e2bd':'#f4b869';ctx.fillRect(n*1000/detail.indices.length,0,Math.ceil(1000/detail.indices.length),25);});}
async function openRecord(r){stop();stopVideo();selected=r;$('error').textContent='';$('recordTitle').textContent=r.label;$('recordMeta').textContent=[r.environment,r.condition,r.person_id].filter(Boolean).join(' · ');$('sequencePanel').hidden=mode!=='frames';$('videoPanel').hidden=mode!=='videos';$('viewer').showModal();
 if(mode==='videos'){$('video').hidden=false;$('video').src=`${api}videos/${r.id}/source`;$('transcode').disabled=!catalog.ffmpeg;return;}
 try{detail=await json(`${api}recordings/${r.sequence_id}`);if(selected!==r)return;$('position').max=detail.indices.length-1;$('position').value=0;
 for(const option of $('stage').options)option.disabled=(option.value.startsWith('cached_')&&!detail.cached_indices.length)||(['live_background','live_difference'].includes(option.value)&&detail.preprocessing.mode!=='background_v4');
 $('stage').value='overlay';$('boxes').checked=true;$('regions').value=JSON.stringify(detail.preprocessing.exclude_regions||[],null,2);$('previewState').textContent=detail.preview_override?'Vorschauparameter aktiv; Cache unverändert.':'Parameter aus der geladenen Konfiguration.';$('parameters').textContent=JSON.stringify(detail.preprocessing,null,2);
 $('coverage').textContent=JSON.stringify({version:detail.version,split:detail.split,source_frames:detail.indices.length,cached_frames:detail.cached_indices.length,mask_frames:detail.mask_indices.length,valid_16_frame_windows:detail.eligible_windows_16,excluded:detail.exclusion,quality_flags:detail.quality_flags},null,2);drawTimeline();await displayFrame();}catch(e){$('error').textContent=e.message;}}
async function displayFrame(){if(!detail||!selected)return;const current=++generation;if(abort)abort.abort();abort=new AbortController();const signal=abort.signal;const position=Number($('position').value);const preset=$('preset').value;
 const query=`position=${position}&preset=${preset}`;const stages=[$('boxes').checked?'exclusions':'raw',$('stage').value];let fresh=[];
 try{const results=await Promise.all(stages.map(async stage=>{const r=await fetch(`${api}frames/${selected.sequence_id}?${query}&stage=${stage}`,{signal});if(!r.ok){const e=await r.json();throw Error(e.error);}return await r.blob();}));fresh=results.map(blob=>URL.createObjectURL(blob));
 const inspection=await json(`${api}inspection/${selected.sequence_id}?position=${position}`,signal);
 if(current!==generation){fresh.forEach(URL.revokeObjectURL);return;}
 urls.forEach(URL.revokeObjectURL);urls=fresh;$('original').src=urls[0];$('processed').src=urls[1];$('inspection').textContent=JSON.stringify(inspection,null,2);$('filterStatus').textContent=inspection.excluded_pixels===undefined?'Detektion nicht verfügbar: '+inspection.reason:inspection.excluded_pixels===0?'Keine Bildbereiche ausgeschlossen.':`${inspection.excluded_pixels} Arbeitspixel ausgeschlossen · ${inspection.mask_pixels_in_excluded_regions} Maskenpixel im ausgeschlossenen Bereich (erwartet: 0).`; $('frameLabel').textContent=`${position+1}/${detail.indices.length} · Quellindex ${detail.indices[position]}`;$('error').textContent='';
 }catch(e){fresh.forEach(URL.revokeObjectURL);if(e.name!=='AbortError'){$('error').textContent=e.message;stop();}}
}
async function playback(){const epoch=playEpoch;while(playing&&epoch===playEpoch){const start=performance.now();await displayFrame();if(!playing||epoch!==playEpoch)break;const position=Number($('position').value);if(position>=Number($('position').max)){stop();break;}await new Promise(r=>setTimeout(r,Math.max(0,1000/Math.min(30,Math.max(1,Number($('fps').value)||8))-(performance.now()-start))));if(!playing||epoch!==playEpoch)break;$('position').value=position+1;}}
$('play').onclick=()=>{if(playing){stop();return;}playing=true;$('play').textContent='Ⅱ Pause';playback();};
$('position').oninput=()=>{stop();displayFrame();};for(const id of ['stage','preset','boxes'])$(id).onchange=()=>{stop();displayFrame();};
$('previous').onclick=()=>{stop();$('position').value=Math.max(0,Number($('position').value)-1);displayFrame();};$('next').onclick=()=>{stop();$('position').value=Math.min(Number($('position').max),Number($('position').value)+1);displayFrame();};
$('close').onclick=close;$('viewer').addEventListener('cancel',e=>{e.preventDefault();close();});
$('nativeVideo').onclick=()=>{stopVideo();$('video').hidden=false;$('video').src=`${api}videos/${selected.id}/source`;};
$('transcode').onclick=()=>{stopVideo();$('video').hidden=true;$('videoPreview').hidden=false;$('videoPreview').src=`${api}videos/${selected.id}/preview?preset=fast&start=${Math.max(0,Number($('videoStart').value)||0)}`;};$('stopVideo').onclick=stopVideo;
$('video').onerror=()=>{$('error').textContent='Browser kann dieses Format nicht abspielen. FFmpeg-Vorschau versuchen.';};$('videoPreview').onerror=()=>{$('error').textContent='Videovorschau konnte nicht gestartet werden; FFmpeg-Verfügbarkeit und Server prüfen.';};
async function showProfile(){const person=$('person').value;$('profile').hidden=!person;if(!person)return;try{const p=await json(`${api}people/${person}`);if($('person').value!==person)return;$('profile').replaceChildren(text('h2',p.person_id),text('p',`${p.recordings.length} Repräsentations-Aufnahmen · ${p.environments.join(', ')} · Split: ${p.splits.join(', ')||'noch nicht vorbereitet'}`),text('p',p.identity_note,'small'));}catch(e){$('status').textContent=e.message;}}
$('openProfile').onclick=()=>{const person=selected.person_id;close();$('person').value=person;limit=48;render();showProfile();};
for(const id of filters)$(id).onchange=()=>{limit=48;render();if(id==='person')showProfile();};$('search').oninput=()=>{limit=48;render();};$('more').onclick=()=>{limit+=48;render();};
$('reset').onclick=()=>{filters.forEach(id=>$(id).value='');$('search').value='';$('profile').hidden=true;limit=48;render();};
$('framesTab').onclick=()=>{mode='frames';limit=48;render();showProfile();};$('videosTab').onclick=()=>{mode='videos';limit=48;render();$('profile').hidden=true;};
(async()=>{try{catalog=await json(api+'catalog');for(const p of [...new Set(catalog.recordings.map(r=>r.person_id))].sort()){const o=text('option',p);o.value=p;$('person').append(o);}for(const [n,label] of [[catalog.recordings.length,'Repräsentations-Aufnahmen'],[catalog.persons,'Personenlabels'],[catalog.videos.length,'Originalvideos']]){const c=document.createElement('div');c.className='stat';c.append(text('strong',n),text('span',label));$('stats').append(c);}$('status').textContent=catalog.version;render();}catch(e){$('status').textContent=e.message;}})();

async function updateExclusions(reset){
 stop();const record=selected;if(!record)return;
 try{
  const regions=reset?null:JSON.parse($('regions').value);
  const response=await fetch(`${api}exclusions/${record.sequence_id}`,{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({regions})});
  const value=await response.json();if(!response.ok)throw Error(value.error);
  if(selected!==record)return;detail=value;
  $('regions').value=JSON.stringify(detail.preprocessing.exclude_regions||[],null,2);
  $('parameters').textContent=JSON.stringify(detail.preprocessing,null,2);
  $('previewState').textContent=detail.preview_override?'Vorschauparameter aktiv; Cache und Training unverändert.':'Parameter aus der geladenen Konfiguration.';
  $('stage').value='overlay';$('boxes').checked=true;await displayFrame();
 }catch(e){$('error').textContent=e.message;}
}
$('applyRegions').onclick=()=>updateExclusions(false);
$('resetRegions').onclick=()=>updateExclusions(true);
