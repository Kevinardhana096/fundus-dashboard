const $ = selector => document.querySelector(selector);
const categories = ['Normal','Diabetes','Glaukoma','Katarak','Degenerasi makula terkait usia','Hipertensi','Miopia','Penyakit atau abnormalitas lainnya'];
const sides = ['left','right'];
const names = ['Mata kiri','Mata kanan'];
const images = {};
const predict = $('#predict'), label = $('#label'), maps = $('#maps'), message = $('#message');
let count = 0, busy = false, results = null;
const percent = score => (score*100).toFixed(2).replace('.',',')+'%';
const emptyHint = $('#hint').textContent;
const icon = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V3m-5 5 5-5 5 5M4 14v5q0 2 2 2h12q2 0 2-2v-5"/></svg>';
categories.forEach((name,i)=>label.add(new Option(name,i)));
const fold = $('#fold');
for(let i=0;i<5;i++) fold.add(new Option('Fold '+i,i));
let analysis = null;
function drawBranches(){
 const data = fold.value==='mean' ? analysis.mean : analysis.folds[Number(fold.value)];
 $('#branchRows').innerHTML = categories.map((name,i)=>{
   const bars = data.weights[i].map(w=>'<span style="width:'+w*100+'%"></span>').join('');
   const columns = ['Kiri','Kanan','Bilateral'].map((side,j)=>
     '<div class="branchValue"><span>'+side+'</span><b>'+percent(data.weights[i][j])+'</b><div>'+percent(data.probabilities[i][j])+'</div></div>'
   ).join('');
   return '<div class="branchRow" data-index="'+i+'"><div>'+name+'</div><div class="stack" aria-hidden="true">'+bars+'</div>'+columns+'<div class="patient"><span>Pasien</span>'+percent(data.scores[i])+'</div></div>';
 }).join('');
 highlightCategory();
}
function highlightCategory(){
 document.querySelectorAll('#branchRows .branchRow').forEach(row=>row.classList.toggle('selected',row.dataset.index===label.value));
}
fold.onchange=drawBranches;
function table(scores,branches){
 analysis=branches;
 fold.value='mean';
 fold.disabled=!branches;
 $('#branchData').hidden=!branches;
 $('#branchRows').replaceChildren();
 $('#branchHint').textContent=branches?'Angka tebal menunjukkan bobot. Angka di bawahnya menunjukkan probabilitas cabang.':scores?'Buka versi dasbor di port 8795 untuk melihat bobot cabang.':'Jalankan prediksi untuk melihat bobot dan probabilitas ketiga cabang per kategori.';
 results = scores;
 const positives = scores ? categories.filter((_,i)=>scores[i]>=.5) : [];
 const conflict = scores && scores[0]>=.5 && positives.length>1;
 $('#conflict').hidden = !conflict;
 $('#conflict span').textContent = conflict ? 'Normal dan '+positives.slice(1).join(', ')+' sama-sama mencapai ambang 50%.' : '';
 $('#interpret').hidden = true;
 $('.cam h2').textContent = 'Visualisasi LayerCAM';
 $('tbody').innerHTML = categories.map((name,i)=>{
   const score = scores?.[i], positive = score >= .5;
   const value = scores ? percent(score) : '—';
   return '<tr><td>'+name+'</td><td>'+value+'<i><span style="width:'+((score||0)*100)+'%"></span></i></td><td class="'+(positive?'pos':'')+'">'+(scores?(positive?'Positif':'Negatif'):'—')+'</td></tr>';
 }).join('');
 label.value = '';
 if(branches)drawBranches();
 label.disabled = !scores;
 maps.hidden = true;
 maps.replaceChildren();
 $('#hint').textContent = emptyHint;
}
function update(){
 const ready = sides.every(side=>images[side]);
 const duplicate = ready && images.left===images.right;
 $('#review').hidden = !ready || duplicate || Boolean(results);
 predict.disabled = busy || !ready || duplicate;
 predict.textContent = busy?'Memproses…':count===5?'Jalankan prediksi  →':'Pratinjau praproses  →';
 for(const el of document.querySelectorAll('.drop,#reset,#example')) el.disabled=busy;
 if(!busy) message.textContent = count<5?'Mode pratinjau · '+count+'/5 bobot A4 tersedia.':ready?'Kedua citra siap diproses.':'Lengkapi kedua citra untuk memulai.';
 if(!busy && duplicate) message.textContent='Berkas kiri dan kanan identik. Ganti salah satu citra.';
 if(!busy && results) message.textContent='Prediksi selesai · 5 model A4 · 8 kategori';
}
async function status(){
 const res = await fetch('/status');
 const state = await res.json();
 count = state.count;
 $('#example').hidden = !state.examples;
 $('#weights').textContent = count+'/5 berkas bobot A4 ditemukan. '+(count===5?'Bobot diperiksa saat prediksi.':'Pratinjau menampilkan hasil pemotongan, CLAHE, dan perubahan ukuran.');
 update();
}
function show(side,data){
 const node = $('#'+side);
 images[side]=data;
 node.innerHTML = data?'<img alt="Pratinjau"><em>Ganti citra</em>':icon+'Pilih citra<span>atau tarik ke sini</span>';
 if(data) node.querySelector('img').src=data;
 table();
}
async function read(file){
 if(!['image/jpeg','image/png'].includes(file.type)||file.size>10485760)throw Error('Gunakan JPG atau PNG hingga 10 MB.');
 const data = await new Promise((resolve,reject)=>{
  const reader=new FileReader();
  reader.onload=()=>resolve(reader.result);
  reader.onerror=()=>reject(Error('Berkas gagal dibaca.'));
  reader.readAsDataURL(file);
 });
 const img=new Image();
 img.src=data;
 try{await img.decode()}catch{throw Error('Citra rusak. Pilih berkas lain.')}
 if(img.width*img.height>20000000)throw Error('Ukuran citra melebihi 20 megapiksel.');
 return data;
}
async function task(action){
 if(busy)return;
 busy=true;
 label.disabled=true;
 update();
 message.textContent='Sedang memproses…';
 let error;
 try{ await action() }catch(e){error=e.message}
 finally{
  busy=false;
  label.disabled=!results;
  update();
  if(error)message.textContent=error;
 }
}
sides.forEach((side,i)=>{
 const node=document.createElement('div');
 node.className='eye';
 node.innerHTML='<b>'+(i?'OD':'OS')+'</b>'+names[i]+'<button class="drop" id="'+side+'" aria-label="Pilih citra '+names[i]+'"></button><input type="file" accept="image/jpeg,image/png" hidden>';
 $('#uploads').append(node);
 const button=node.querySelector('button'),file=node.querySelector('input');
 show(side,null);
 const load=f=>task(async()=>{show(side,null);show(side,await read(f));await status()});
 button.onclick=()=>file.click();
 file.onchange=()=>{if(file.files[0])load(file.files[0]);file.value=''};
 button.ondragover=e=>{e.preventDefault();button.classList.add('over')};
 button.ondragleave=()=>button.classList.remove('over');
 button.ondrop=e=>{e.preventDefault();button.ondragleave();if(e.dataTransfer.files[0])load(e.dataTransfer.files[0])};
});
$('#reset').onclick=()=>{sides.forEach(side=>show(side,null));update()};
$('#example').onclick=()=>task(async()=>{
 const data=await Promise.all(sides.map(async side=>read(await (await fetch('/'+side)).blob())));
 sides.forEach((side,i)=>show(side,data[i]));
 await status();
});
$('#info').onclick=()=>{status();$('dialog').showModal()};
$('#close').onclick=()=>$('dialog').close();
async function run(index){
 const payload={label:index};
 for(const side of sides)payload[side]=images[side].split(',')[1];
 const preview=count!==5;
 const res=await fetch(preview?'/preview':'/analyze',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)});
 const data=await res.json();
 if(!res.ok)throw Error(data.error);
 if(data.scores)table(data.scores,data.branches);
 if(data.maps){
  $('.cam h2').textContent = preview?'Hasil praproses':'Visualisasi LayerCAM';
  maps.innerHTML=data.maps.map((src,i)=>'<figure><img alt="'+names[i]+'" src="'+src+'"><figcaption>'+names[i]+'</figcaption></figure>').join('');
  maps.hidden=false;
  $('#interpret').hidden=preview;
  $('#hint').textContent=preview?'Pratinjau masukan model setelah CLAHE · 512 × 512 piksel. LayerCAM tersedia setelah prediksi.':categories[index]+' · '+percent(results[index])+' · '+(results[index]>=.5?'Positif':'Negatif')+' pada tingkat pasien';
  $('.cam').scrollIntoView({behavior:'smooth',block:'start'});
 }
}
predict.onclick=()=>task(async()=>{table();await status();await run(null)});
label.onchange=()=>{
 highlightCategory();
 maps.hidden=true;
 $('#interpret').hidden=true;
 $('#hint').textContent=emptyHint;
 if(label.value!=='')task(()=>run(Number(label.value)));
};
update();
status().catch(()=>message.textContent='Server lokal tidak terhubung.');
