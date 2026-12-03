@echo off
rem Deletes the temporary files that LaTeX and its helper tools (BibTeX/Biber, latexmk,
rem SyncTeX, hyperref, beamer, makeindex, glossaries, minted) write during compilation.
rem
rem A file is removed only if its base name matches a .tex file in the same folder, so for
rem "report.tex" it removes "report.aux", "report.log" and so on. Sources (.tex, .bib, .sty,
rem .bst), figures and every PDF are left alone. The script works on the folder it sits in
rem and on all of its subfolders, so the .aux files of \include'd sections are covered too.

setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

rem LaTeX itself, hyperref and lists of figures, tables, algorithms and listings
set "EXTS=aux log out toc lof lot loa lol xdv"
rem Bibliography (BibTeX and Biber)
set "EXTS=%EXTS% bbl blg bcf run.xml"
rem latexmk bookkeeping
set "EXTS=%EXTS% fdb_latexmk fls"
rem Beamer
set "EXTS=%EXTS% nav snm vrb"
rem Index, glossary and nomenclature (makeindex, makeglossaries, nomencl)
set "EXTS=%EXTS% idx ilg ind glo gls glg ist acn acr alg nlo nls"
rem Other packages (thmtools, todonotes, tex4ht, pythontex, ...)
set "EXTS=%EXTS% brf thm tdo xref auxlock mw pytxcode"
rem SyncTeX (editor/PDF jump data). The quoted ones are leftovers of an interrupted run.
set "EXTS=%EXTS% synctex synctex.gz "synctex(busy)" "synctex.gz(busy)""

set /a COUNT=0
set /a FAILED=0

for /r %%T in (*.tex) do (
    for %%E in (%EXTS%) do (
        if exist "%%~dpnT.%%~E" (
            del /f /q "%%~dpnT.%%~E" 2>nul
            if exist "%%~dpnT.%%~E" (
                echo Could not delete "%%~nT.%%~E", it may be open in another program.
                set /a FAILED+=1
            ) else (
                echo Deleted "%%~nT.%%~E"
                set /a COUNT+=1
            )
        )
    )
)

rem Folders made by minted (code highlighting) and by the svg package
for /d /r %%D in (*) do (
    if exist "%%D\" (
        set "DIRNAME=%%~nxD"
        call :remove_cache_folder "%%D"
    )
)

echo.
if %COUNT%==0 if %FAILED%==0 echo Nothing to clean.
if not %COUNT%==0 echo Removed %COUNT% item(s).
if not %FAILED%==0 echo %FAILED% item(s) could not be removed. Close the PDF viewer or editor and run this again.

popd

rem Keep the window open when the script was started by double-clicking it.
rem Commented out so the window closes on its own when the script finishes.
rem setlocal EnableDelayedExpansion
rem set "CMDL=!cmdcmdline!"
rem if /i not "!CMDL:%~nx0=!"=="!CMDL!" pause
rem endlocal
exit /b 0


:remove_cache_folder
rem %1 is a folder path. It is removed only if it is a minted or svg cache folder.
set "IS_CACHE="
if /i "%DIRNAME%"=="svg-inkscape" set "IS_CACHE=1"
if /i "%DIRNAME:~0,7%"=="_minted" set "IS_CACHE=1"
if not defined IS_CACHE exit /b 0
rd /s /q "%~1" 2>nul
if exist "%~1\" (
    echo Could not delete folder "%DIRNAME%", a file in it may be open.
    set /a FAILED+=1
) else (
    echo Deleted folder "%DIRNAME%"
    set /a COUNT+=1
)
exit /b 0
