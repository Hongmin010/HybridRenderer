# 메인 화면의 DX12 / CUDA / OptiX 전체 패스

Lambert 확산, 이상적인 거울, 매끈한 유리, Beckmann 거친 금속 재질에서 직접광과 [최대 8회 간접 반사](Multi_Bounce_Indirect.md)를 계산한다.
방향광, 점광원, 사각형 면광원을 한 장면에서 함께 사용할 수 있다.
사각형 면광원은 광원 표본과 BSDF 표본의 기여를 MIS로 합친다.
[프레임 누적](Temporal_Accumulation.md)과 [GPU/CPU 계측](Frame_Timing.md)을 지원한다.

```text
RasterGBufferPass (DX12) → Albedo RGBA8 / World Normal RGBA16F / D3D Depth R32F / Object Key R32_UINT / View Depth R32F
SurfaceInputPass (CUDA) → Position / normalized Normal / Object Key / Albedo / Valid (48-byte GPU packet)
OptixTracePass (OptiX) → 방향광 ShadowResult, 직접광, 간접광
TemporalAccumulationPass (CUDA) → 직접광과 간접광을 선형 공간에서 누적
CompositePass (DX12) → 직접광 + 간접광 → linear HDR RGBA16F
ToneMapPass (DX12) → Exposure → Reinhard → exact piecewise sRGB → UNORM BackBuffer
Present
```

현재 여섯 핵심 패스다. GI는 OptixTracePass에서 생성하고 별도 CUDA pass에서 누적한다. primary visibility는
raster가 결정하며 OptiX는 shadow와 secondary ray를 처리한다. 정적 GAS는 초기화 때
한 번 만든다. 메인과 headless 검사는 같은 HybridFramePipeline을 사용한다.
Raster의 임시 RT0는 hybrid 최종 합성에서 읽지 않는다.

### 첫 표면 위치 복원

하이브리드 경로는 래스터 단계에서 원근 보간한 뷰 공간 z를 별도의 R32F 타깃에 기록한다.
CUDA는 픽셀 중심에서 얻은 카메라 광선에 뷰 깊이를 곱하고 카메라 위치를 더해 세계 좌표를 만든다.
이 방식으로 Bidir Room의 먼 천장에서 발생하던 깊이 역투영의 위치 오차를 줄인다.
D3D의 투영 깊이는 합성과 디버그 표시 및 캡처에 사용한다. R32F 뷰 깊이는 픽셀당
4바이트이며, CUDA 입력에서는 기존 투영 깊이 복사를 대신한다.

### 첫 표면과 후속 표면의 재질 조회

DX12는 G-buffer의 `R32_UINT` 타깃에 객체 번호와 앞뒷면을 기록한다. CUDA는 그 키를 기존 표면 입력 패킷에 포함한다.
OptiX는 첫 표면의 키와 후속 교차의 SBT 객체 번호로 같은 GPU 재질 테이블을 조회한다.
발광체 번호는 재질 테이블에 저장하고, DX12 알베도 채널은 디버그 표시에 사용한다.
재질 테이블에는 BSDF 종류와 선형 RGB 반사율을 저장한다. 첫 표면과 후속 표면에 같은 정밀도의 반사율을 사용한다.

OptiX의 직접광과 간접 경로는 테이블의 BSDF 모델과 파라미터로 공통 `Eval`, `Sample`, `Pdf`를 호출한다.
면광원 MIS의 연속 샘플은 두 기법의 입체각 PDF를 비교한다. 이산 BSDF 샘플은
광원 면적 샘플과 같은 밀도로 비교할 수 없으므로 BSDF 기법의 가중치를 1로 둔다.
첫 표면의 방향광에도 공통 `Eval`을
적용하고 기존 그림자 광선의 가시성을 재사용한다. 방향광만 있는 씬은 간접광과
그림자를 적용하기 전 직접광을 전달하며, 여러 광원이 있는 씬은 그림자를 적용한 직접광도 함께 전달한다.

## 실행과 조작

```powershell
.\build\Release\HybridTracer.exe --scene .\Scenes\Studio.xml --bounces 2
```

창을 선택하고 숫자 키를 누른다. 왼쪽 드래그로 orbit, 휠로 zoom한다.

| 키 | 보기 |
|---:|---|
| 1 | 그림자 적용 직접광 + 간접광 |
| 2 | Albedo |
| 3 | World Normal |
| 4 | Depth 대비 표시 |
| 5 | 첫 표면의 광원 가시성. 혼합 광원은 그림자 적용 전후의 직접광 RGB 합의 비율 |
| 6 | A의 direct shadow만 끈 direct + 같은 indirect |
| 7 | shadowed Direct only |
| 8 | Indirect only, 검은 배경 |

기본은 4 spp/frame, 새 seed, 누적 ON이다. T로 누적 전환, R로 초기화한다. 카메라를 멈추면 노이즈가 줄고 이동 중에는 초기화된다. denoise는 아직 없다.
배경은 표시색일 뿐 환경광이 아니다. 2~5 raw 진단은 ToneMap/sRGB를 우회한다.

### 광원 선택과 장면 설정

앱과 `HybridTracerBenchmark.exe`는 `--scene`으로 씬 파일을 연다. 경로를 생략하면
실행 파일 옆의 `Scenes/Default.xml`을 읽는다. [기본 씬](../Scenes/Default.xml)과
[스튜디오 예제](../Scenes/Studio.xml)를 복사해서 씬별 물체와 광원을 편집할 수 있다.
실행할 때 지정한 XML을 읽으므로 파일을 편집한 뒤 앱을 다시 열면 된다.

```xml
<scene>
  <objects>
    <plane position="0 -1 0" scale="4 1 4" albedo="0.45 0.45 0.45"/>
    <cube scale="0.7 0.7 0.7" albedo="0.8 0.1 0.08"/>
  </objects>
  <lights>
    <point position="-2 3 -2" color="1 0.78 0.61" intensity="22"/>
    <rectangle center="1.5 4 -0.5" half_u="1.25 0 0" half_v="0 0 0.8" radiance="5"/>
  </lights>
</scene>
```

- `<objects>`에 기본 `cube`와 `plane`을 배치할 수 있다. `position`, `rotation`(라디안),
  `scale`, 선형 RGB `albedo`는 생략할 수 있다. 각 기본 도형의 로컬 크기는 2이고
  `plane`은 노멀이 +Y인 XZ 평면이다.
- 객체의 `bsdf="mirror"`는 거울 정반사를 선택한다. `albedo`는 거울의 선형 RGB 반사율이 된다.
- 객체의 `bsdf="dielectric"`는 매끈한 유리를 선택한다. `int_ior`와 `ext_ior`의 기본값은 각각
  1.5와 1.0이며, `albedo`는 인터페이스를 통과하는 빛의 선형 RGB 투과 색이다.
- 객체의 `bsdf="roughconductor"`는 등방성 Beckmann 금속을 선택한다. `eta`와 `k`는 RGB
  광학 상수이고 `alpha`는 거칠기다. `albedo`는 정반사 성분에 곱하는 색이다.
- `<lights>`에는 원하는 광원만 작성한다. 같은 종류를 여러 번 등록할 수 있고,
  `<lights/>`는 광원 0개다. 광원의 `color` 기본값은 선형 RGB 흰색이다.
- `directional`은 표면에서 광원을 향하는 `direction` 벡터와 `irradiance`를 받는다.
  `point`는 `position`과 `intensity`를 받는다.
  `rectangle`은 `center`, 두 반변 벡터 `half_u`, `half_v`, `radiance`를 받는다.
- 방향광 한 개를 제외한 나머지 광원은 최대 16개다. 점광원과 면광원의 그림자 광선은
  광원 위치까지 추적한다. 사각형은 `half_u × half_v` 방향으로 발광하는 가상 발광판이다.

### 사각형 면광원 MIS

첫 표면과 각 간접 반사 표면에서 광원마다 면적 표본 하나를 뽑고, 같은 BSDF 반사 방향과 사각형의 교차도 평가한다.
광원 PDF는 `거리² / (면적 × 광원 쪽 코사인)`으로 입체각 PDF에 맞춘 뒤, 제곱 PDF 기반 power heuristic을 양쪽에 적용한다.
씬에 도형으로 등록되지 않은 사각형 광원도 같은 방식으로 평가할 수 있도록 광원의 사각형을 직접 교차 검사한다.
두 표본 모두 광원까지의 구간에서 가림을 검사하며, 다음 간접 반사에 도달한 표면의 발광을 다시 더하지 않는다.
방향광과 점광원은 기존 직접광 식을 사용한다.

거울은 출사 방향과 노멀에서 유일한 반사 방향을 구한다. 연속 방향에 대한 `Eval`과 `Pdf`는 0이며,
반사 방향의 `Sample`은 확률질량 1과 거울 반사율을 돌려준다. 반사 광선이 면광원에 닿을 때에는
기존 면광원 가시성 검사에서 가림을 확인하고 BSDF 샘플의 MIS 가중치 1을 사용한다.
첫 표면에서 바로 보이는 거울 속 면광원은 Direct 보기에, 후속 표면을 거친 반사는 Indirect 보기에 포함된다.

### 거울 씬

`Scenes/Mirror.xml`은 Mitsuba 3의 `conductor`에 `material="none"`인 이상 거울을 사용한다.
색을 지정할 때는 상수 RGB 또는 스칼라 `specular_reflectance`를 쓴다.

```powershell
.\build\Release\HybridTracer.exe --scene .\Scenes\Mirror.xml --bounces 2
```

### 매끈한 유리 씬

`Scenes/Glass.xml`은 Mitsuba 3의 `dielectric`과 내부·외부 굴절률을 각각 1.5와 1.0으로 지정한
닫힌 유리판이다. 수치형 `int_ior`, `ext_ior`와 상수 RGB 또는 스칼라 `specular_transmittance`를
읽는다. Mitsuba XML에서 굴절률을 생략하면 해당 포맷의 BK7과 공기 기본값을 쓴다.

래스터 첫 교차의 앞뒷면 비트와 OptiX 후속 교차의 앞뒷면을 이용해 입사·투과 매질의 굴절률을
선택한다. 반사 광선의 원점은 입사 쪽, 투과 광선의 원점은 투과 쪽으로 이동한다.
BSDF는 프레넬 반사율과 투과율을 이산 확률로 사용하며 전반사에서는 반사 확률이 1이다.
투과 throughput에 복사휘도 변환 계수 `(eta_i/eta_t)^2`를 곱한다.
이 구현은 카메라 경로의 매끈한 유전체 인터페이스를 지원한다.

```powershell
.\build\Release\HybridTracer.exe --scene .\Scenes\Glass.xml --bounces 3
```

### 거친 금속

Mitsuba 3의 등방성 `roughconductor`에서 `distribution="beckmann"`, `alpha`, RGB `eta/k`,
상수 `specular_reflectance`를 읽는다. 단일 BSDF를 감싼 `twosided`도 적용한다.
Bitterli의 Veach Bidir Room은 이 구성으로 램프 재질을 지정한다.

BSDF는 Beckmann 미세면 분포, Smith 가림과 복소 굴절률 프레넬을 적용한다.
미세면 법선을 `D(h) cos(theta_h)`로 샘플링하고 반사 방향의 입체각 PDF로 변환한다.
면광원 MIS는 이 PDF를 사용한다. Mitsuba는 기본 설정에서 보이는 미세면 위주로 샘플링한다.
두 샘플링 방식은 같은 BRDF를 적분한다.

PDF 가중치와 델타 광원 처리는 [Mitsuba 3의 path integrator](https://github.com/mitsuba-renderer/mitsuba3/blob/v3.6.0/src/integrators/path.cpp#L170)와 대조했다.
유한 광원까지의 가림 검사는 [RoyalTracer의 직접광 경로](https://github.com/Royal-Project-Group/royaltracer/blob/fae76756d42d1c36af0c558f24f24017d8dded35/backend/src/raytracer/kernelFiles/KernelLights.h#L62)와 NVIDIA OptiX SDK의 `optixPathTracer` 예제를 참고했다.

### 외부 OBJ 메시

Mitsuba 3 XML의 `<shape type="obj">`는 씬 파일을 기준으로 `filename`을 해석한다. 같은 OBJ와 노멀·UV 옵션을 참조하는 객체는 메시를 공유한다. XML의 재질 참조와 객체 변환은 객체마다 적용하며, 정점 위치·법선·UV와 32비트 삼각형 인덱스는 공통 메시 데이터로 변환해 DX12와 OptiX에 전달한다.

`face_normals`로 평면 노멀을 선택할 수 있고, 정점 노멀이 없는 경우 공유 정점에 대해 각도 가중 노멀을 생성한다. `flip_tex_coords`의 기본값은 Mitsuba처럼 `true`다. OBJ 파싱에는 MIT 라이선스의 [tinyobjloader v2.0.0rc13](https://github.com/tinyobjloader/tinyobjloader/tree/v2.0.0rc13)을 사용한다.

```powershell
.\build\Release\HybridTracer.exe --scene .\Scenes\ObjMeshSample\scene.xml --bounces 2
```

같은 OBJ를 서로 다른 확산 재질과 노멀 설정으로 배치한 예제다. OBJ 발광체는 후속 광원 확장 대상이다.

### Bitterli Cornell Box

```powershell
.\build\Release\HybridTracer.exe --scene .\Scenes\CornellBox\scene_v3.xml --bounces 1
```

앱, 벤치마크, HDR 캡처 도구에서 같은 Mitsuba 3 XML을 열 수 있다. 현재 읽는 항목은
원근 카메라의 FOV와 필름 크기, 큐브와 사각형의 `to_world` 행렬, RGB 확산·양면
확산 재질, 사각형에 붙은 면광원이다. Cornell Box는 1024×1024 카메라에서 열리고,
천장 발광판이 카메라에 보이며 색 벽과 상자를 비춘다. 채택한 샘플 수와 반사 횟수는
HybridTracer 실행 설정을 따른다. 원본 XML 옆에 배포본 라이선스를 함께 보관한다.

## API 간 동기화와 수명

```text
CPU: 이전 프레임 완료 대기 (한 세트의 frame 자원 재사용 보호)
DX12: Raster, G-buffer RT → COMMON, ExecuteCommandLists, raster-ready Signal
CUDA: raster-ready Wait, G-buffer → SurfaceInput, OptiX launch
CUDA: raw indirect → temporal mean (same stream)
CUDA: private shadow → shared shadow, shadow-ready Signal
CUDA: selected raw/temporal indirect → shared indirect, indirect-ready Signal
DX12: 두 ready fence Wait, G-buffer / 두 buffer → PIXEL_SHADER_RESOURCE
DX12: Composite → ToneMap → optional DebugView → Present
DX12: 공유 structured buffers → COMMON 복귀
```

두 출력은 byte 크기를 받는 기존 SharedShadowBuffer 구현을 각각 재사용한다.
fence마다 signaler가 하나이고 값은 증가한다. SurfaceInput의 done은 OptiX 완료를
의미하지 않는다. 각 output ready fence는 해당 GPU copy 뒤에 signal한다.

메인의 SurfaceInput은 readback=false, GI 진단 buffer도 할당하지 않는다. 작은
카메라/launch parameter upload 외에 이미지 CPU 전송은 없다. G-buffer, SurfaceInput,
outputs, HDR와 pinned parameter가 한 세트여서 현재는 프레임 완료 뒤 재사용한다.
frame 자원 분리와 overlap은 후속 작업이다.

SubmitAndContinue는 raster 제출 뒤 command list만 reset한다. allocator reset은 기존
frame fence로 보호한다. 종료 시 DX12 queue의 CUDA wait까지 완료한 뒤 views → 공유
output mappings → trace → GAS → CUDA owner 순서로 해제한다.

## 합성과 검증

```text
E = LightColor * Intensity       // perpendicular-plane irradiance, default intensity=pi
directionalDirect = BSDF.Eval(material, N, L, Wo) * E * max(N·L,0) * visibility
HDR = direct + indirect         // both include the BSDF and may be temporally accumulated
display = sRGB(Reinhard(HDR * Exposure))
```

HybridTracerIndirectTest는 CPU 원본 삼각형 교차와 radiometry로 GI를 검증한다.
HybridTracerCompositeTest는 321×181 / 1280×720에서 10프레임씩 같은 pipeline을 실행한다.

- DX12와 CUDA private shadow/indirect 전 바이트 일치.
- 전 픽셀의 primary shadow hit/miss, 거리와 object를 CPU scene과 비교.
  CPU와 OptiX의 교차가 다르면 삼각형 모서리의 FP32 반올림 범위와 보고된 차폐 물체의 거리를 추가로 검사한다.
- 첫 표면의 방향광은 재질 테이블 반사율을 사용하는지 해석해와 비교하며, 혼합 광원은
  그림자 적용 전후의 방향광 기여를 확인한다.
- 전 픽셀 HDR 합성, raw debug, Reinhard/sRGB와 alpha/finite 확인.
- 고정 seed의 shadow on/off, HDR>1, 어두운 sRGB 선형 구간과 8개 보기.
- D3D12 warning/error와 예상 밖 OptiX warning/error 발생 시 실패.

전체 CTest는 20개다. 누적 수학/전체 프레임/이동 초기화 검사까지 추가했다. 기존 single-frame 합성 검사는 누적 OFF로 유지한다. 알려진 내부 launcher allocation notice는 로그/횟수를 남긴다.
[BSDF](CUDA_Diffuse_BSDF.md), [SurfaceHit](Optix_Surface_Hit.md)와 기존 interop/GAS 검사를
유지한다. CPU/readback을 포함한 검사 시간은 GPU frame time이나 FPS가 아니다.

## 빌드와 재검증

기본 옵션은 CUDA/OptiX OFF의 DX12-only 빌드다. 원본 build는 hybrid ON이다.

```powershell
Set-Location -LiteralPath 'C:\GitHub\HybridRenderer\HybridTracer'
$cmakeExe = 'C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe'
$sdk = 'C:\Users\hongm\Documents\ChatGPT\졸업프로젝트\references\optix-sdk-8.0'
& $cmakeExe -S . -B build -DHYBRIDTRACER_ENABLE_HYBRID_RENDERER=ON -DHYBRIDTRACER_BUILD_INTEROP_TEST=ON -DHYBRIDTRACER_BUILD_OPTIX_GAS_TEST=ON "-DHYBRIDTRACER_OPTIX_ROOT=$sdk"
& $cmakeExe --build build --config Debug
& (Join-Path (Split-Path $cmakeExe) 'ctest.exe') --test-dir build -C Debug --output-on-failure
.\build\Debug\HybridTracer.exe --smoke-test
```

smoke-test는 숨겨진 창에서 12프레임, 8개 보기와 카메라 이동을 검사하고 자동 종료한다.

```powershell
Set-Location -LiteralPath 'C:\GitHub\HybridRenderer\HybridTracer\build'
.\Debug\HybridTracerCompositeTest.exe --full-resolution --captures
.\Debug\HybridTracerIndirectTest.exe --samples
```

capture는 실제 GPU 출력으로 고정 seed/32 spp를 쓴다. 현재 폴더에 HybridGI.bmp,
HybridDirect.bmp, HybridIndirect.bmp, HybridUnshadowed.bmp, HybridVisibility.bmp를 쓴다.
GI/direct/indirect는 같은 카메라와 광원이다. SDK는 외부에 유지하며 프로젝트 shader와
NVRTC runtime만 실행 파일 옆에 배치한다.
