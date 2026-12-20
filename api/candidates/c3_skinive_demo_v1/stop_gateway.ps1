$ErrorActionPreference = 'Stop'
$projectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..\..\..'))
& (Join-Path $projectRoot '.cache\skin_multicondition_v1\envs\rfdetr\Scripts\python.exe') (Join-Path $PSScriptRoot 'control.py')
exit $LASTEXITCODE
