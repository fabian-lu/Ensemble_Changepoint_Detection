import { useState, useMemo } from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, ReferenceLine, Scatter } from 'recharts';
import { BarChart3, Download, Eye, MessageSquare, Calendar, TrendingUp, ZoomIn, Filter, Grid, ArrowUp, ArrowDown, Tags } from 'lucide-react';
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from '@/components/ui/card.jsx';
import { Button } from '@/components/ui/button.jsx';
import { Badge } from '@/components/ui/badge.jsx';
import { Switch } from '@/components/ui/switch.jsx';
import { Dialog, DialogContent, DialogHeader, DialogTitle, DialogDescription } from '@/components/ui/dialog.jsx';
import { Alert, AlertDescription } from '@/components/ui/alert.jsx';
// Removed collapsible sections; break details now in a modal
import { Slider } from '@/components/ui/slider.jsx';

const ResultsVisualization = ({ analysisResult, uploadResult, columnConfig }) => {
  const [selectedBreak, setSelectedBreak] = useState(null);
  const [hoveredBreak, setHoveredBreak] = useState(null);
  const [showExplanations, setShowExplanations] = useState({});
  const [dateRange, setDateRange] = useState([0, 100]); // Percentage range for filtering
  const [showGrid, setShowGrid] = useState(true);
  const [showBreakLabels, setShowBreakLabels] = useState(true);
  const [showBreakDirections, setShowBreakDirections] = useState(true);

  if (!analysisResult?.success) {
    return (
      <Card className="w-full">
        <CardContent className="p-6">
          <Alert variant="destructive">
            <AlertDescription>
              Analysis failed: {analysisResult?.error || 'Unknown error'}
            </AlertDescription>
          </Alert>
        </CardContent>
      </Card>
    );
  }

  const result = analysisResult.result;

  // Prepare full chart data - decode CSV data to get complete dataset
  const fullChartData = useMemo(() => {
    if (!uploadResult?.csv_data) return [];

    try {
      // Decode base64 CSV data
      const csvString = atob(uploadResult.csv_data);
      const lines = csvString.trim().split('\n');
      const headers = lines[0].split(',');

      return lines.slice(1).map((line, index) => {
        const values = line.split(',');
        const row = {};
        headers.forEach((header, i) => {
          row[header.trim()] = values[i]?.trim() || '';
        });

        return {
          index,
          date: row[columnConfig.dateColumn],
          value: parseFloat(row[columnConfig.valueColumn]) || 0,
          rawDate: row[columnConfig.dateColumn]
        };
      });
    } catch (e) {
      console.error('Error decoding chart data:', e);
      return [];
    }
  }, [uploadResult?.csv_data, columnConfig]);

  // Filter data based on date range
  const filteredChartData = useMemo(() => {
    if (!fullChartData.length) return [];

    const startIdx = Math.floor((dateRange[0] / 100) * fullChartData.length);
    const endIdx = Math.ceil((dateRange[1] / 100) * fullChartData.length);

    return fullChartData.slice(startIdx, endIdx).map((item, idx) => ({
      ...item,
      displayIndex: startIdx + idx
    }));
  }, [fullChartData, dateRange]);

  // Filter breaks that are visible in current range
  const visibleBreaks = useMemo(() => {
    if (!result?.breaks || !fullChartData.length) return [];

    const startIdx = Math.floor((dateRange[0] / 100) * fullChartData.length);
    const endIdx = Math.ceil((dateRange[1] / 100) * fullChartData.length);

    return result.breaks.filter(bp => bp.index >= startIdx && bp.index <= endIdx);
  }, [result?.breaks, fullChartData.length, dateRange]);

  const toggleExplanation = (breakIndex) => {
    setShowExplanations(prev => ({
      ...prev,
      [breakIndex]: !prev[breakIndex]
    }));
  };

  const exportResults = () => {
    const exportData = {
      summary: result.summary,
      method: result.method,
      breaks: result.breaks,
      metadata: result.metadata,
      timestamp: new Date().toISOString()
    };

    const blob = new Blob([JSON.stringify(exportData, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `structural_break_analysis_${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  // We deliberately do not surface Time Series AI explanation in the UI
  // to avoid coupling to package-specific behavior.

  return (
    <div className="w-full space-y-6">
      {/* Summary Card */}
      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <BarChart3 className="h-5 w-5" />
            Analysis Results
          </CardTitle>
          <CardDescription>
            {result.summary}
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
            <div className="text-center">
              <div className="text-2xl font-bold text-primary">{result.n_breaks}</div>
              <div className="text-sm text-muted-foreground">Breaks Detected</div>
            </div>
            <div className="text-center">
              <div className="text-2xl font-bold">{result.method}</div>
              <div className="text-sm text-muted-foreground">Method Used</div>
            </div>
            <div className="text-center">
              <div className="text-2xl font-bold">{result.metadata?.data_points || 'N/A'}</div>
              <div className="text-sm text-muted-foreground">Data Points</div>
            </div>
            <div className="text-center">
              <div className="text-2xl font-bold">
                {result.metadata?.performance?.execution_time_seconds || 'N/A'}s
              </div>
              <div className="text-sm text-muted-foreground">Execution Time</div>
            </div>
          </div>
          {result.metadata?.date_range && (
            <div className="mt-4 text-center text-sm text-muted-foreground">
              Date Range: <span className="font-medium">{result.metadata.date_range.start}</span> → <span className="font-medium">{result.metadata.date_range.end}</span>
            </div>
          )}
        </CardContent>
      </Card>

      {/* Time Series Analysis (overview) */}
      {result.metadata?.timeseries?.summary && (
        <Card>
          <CardHeader>
            <CardTitle>Time Series Analysis</CardTitle>
            <CardDescription>Overview of series characteristics before break detection</CardDescription>
          </CardHeader>
          <CardContent>
            <pre className="whitespace-pre-wrap text-sm leading-5 p-3 rounded bg-muted/50">
              {result.metadata.timeseries.summary}
            </pre>
          </CardContent>
        </Card>
      )}

      {/* Time Series AI Explanation */}
      {result.metadata?.timeseries_llm && (
        <Card>
          <CardHeader>
            <CardTitle className="flex items-center gap-2">
              <MessageSquare className="h-5 w-5" />
              AI Time Series Analysis
            </CardTitle>
            <CardDescription>LLM-powered insights about the time series characteristics</CardDescription>
          </CardHeader>
          <CardContent className="space-y-4">
            {result.metadata.timeseries_llm.explanation && (
              <div className="p-4 bg-muted/50 rounded-lg">
                <h5 className="text-sm font-medium mb-2">Overall Explanation</h5>
                <p className="text-sm whitespace-pre-wrap">{result.metadata.timeseries_llm.explanation.replace(/={50,}/g, '')}</p>
              </div>
            )}
            {result.metadata.timeseries_llm.insights && result.metadata.timeseries_llm.insights.length > 0 && (
              <div className="p-4 bg-blue-50 dark:bg-blue-950/30 rounded-lg border border-blue-200 dark:border-blue-800">
                <h5 className="text-sm font-medium mb-2 text-blue-800 dark:text-blue-200">Key Insights</h5>
                <ul className="text-sm space-y-1">
                  {result.metadata.timeseries_llm.insights.map((insight, idx) => (
                    <li key={idx} className="flex items-start gap-2 text-blue-700 dark:text-blue-300">
                      <span className="text-blue-500 mt-1">•</span>
                      <span>{insight}</span>
                    </li>
                  ))}
                </ul>
              </div>
            )}
          </CardContent>
        </Card>
      )}

      {/* Time Series Chart */}
      <div className="space-y-4">
          <Card>
            <CardHeader>
              <div className="flex justify-between items-center">
                <CardTitle className="flex items-center gap-2">
                  <TrendingUp className="h-5 w-5" />
                  Time Series with Detected Breaks
                </CardTitle>
                <div className="flex gap-2">
                  <Button variant="outline" size="sm" onClick={() => setDateRange([0, 100])}>
                    <ZoomIn className="h-4 w-4 mr-2" />
                    Reset Zoom
                  </Button>
                  <Button variant="outline" size="sm" onClick={exportResults}>
                    <Download className="h-4 w-4 mr-2" />
                    Export Results
                  </Button>
                </div>
              </div>

              {/* Time Range Filter */}
              <div className="space-y-2">
                <div className="flex items-center gap-2">
                  <Filter className="h-4 w-4" />
                  <span className="text-sm font-medium">Time Range Filter</span>
                  <span className="text-xs text-muted-foreground">
                    ({Math.floor((dateRange[0] / 100) * fullChartData.length)} - {Math.ceil((dateRange[1] / 100) * fullChartData.length)} of {fullChartData.length} points)
                  </span>
                </div>
                <div className="px-3">
                  <Slider
                    value={dateRange}
                    onValueChange={setDateRange}
                    min={0}
                    max={100}
                    step={1}
                    className="w-full"
                  />
                </div>
              </div>
            </CardHeader>
            <CardContent>
              {/* Chart Controls */}
              <div className="flex flex-wrap items-center gap-4 mb-4 p-3 bg-muted/50 rounded-lg">
                <div className="flex items-center gap-2">
                  <Switch checked={showGrid} onCheckedChange={setShowGrid} />
                  <Grid className="h-4 w-4" />
                  <span className="text-sm">Grid Lines</span>
                </div>
                <div className="flex items-center gap-2">
                  <Switch checked={showBreakLabels} onCheckedChange={setShowBreakLabels} />
                  <Tags className="h-4 w-4" />
                  <span className="text-sm">Break Labels</span>
                </div>
                <div className="flex items-center gap-2">
                  <Switch checked={showBreakDirections} onCheckedChange={setShowBreakDirections} />
                  <ArrowUp className="h-4 w-4" />
                  <span className="text-sm">Directions</span>
                </div>
              </div>

              <div className="h-96">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={filteredChartData}>
                    {showGrid && <CartesianGrid strokeDasharray="3 3" />}
                    <XAxis
                      dataKey="displayIndex"
                      type="number"
                      domain={['dataMin', 'dataMax']}
                      interval={0}
                      tickCount={8}
                      tickFormatter={(value) => {
                        const dataPoint = filteredChartData.find(d => d.displayIndex === value);
                        if (dataPoint && dataPoint.rawDate) {
                          const date = new Date(dataPoint.rawDate);
                          return date.toLocaleDateString('en-US', {
                            month: 'short',
                            day: 'numeric',
                            year: filteredChartData.length > 365 ? '2-digit' : undefined
                          });
                        }
                        return value;
                      }}
                    />
                    <YAxis
                      tickFormatter={(value) => value.toFixed(1)}
                    />
                    <Tooltip
                      labelFormatter={(value) => {
                        const dataPoint = filteredChartData.find(d => d.displayIndex === value);
                        return dataPoint ? `Date: ${dataPoint.rawDate} (Index: ${value})` : `Index: ${value}`;
                      }}
                      formatter={(value, name) => [value.toFixed(3), 'Value']}
                    />
                    <Line
                      type="monotone"
                      dataKey="value"
                      stroke="#2563eb"
                      strokeWidth={2}
                      dot={false}
                    />
                    {visibleBreaks.map((breakPoint, index) => {
                      const breakIndex = result.breaks.findIndex(bp => bp.index === breakPoint.index) + 1;
                      const direction = breakPoint.direction || 'unknown';
                      const dateStr = fullChartData[breakPoint.index]?.rawDate || '';
                      const formattedDate = dateStr ? new Date(dateStr).toLocaleDateString('en-US', {
                        month: 'short',
                        day: 'numeric'
                      }) : '';
                      const isHovered = hoveredBreak?.index === breakPoint.index;
                      
                      // Color-code based on direction
                      const labelColor = direction === 'up' ? '#22c55e' : direction === 'down' ? '#ef4444' : '#6b7280';
                      const hoverColor = direction === 'up' ? '#16a34a' : direction === 'down' ? '#dc2626' : '#4b5563';
                      const bgColor = direction === 'up' 
                        ? (isHovered ? "rgba(34,197,94,0.1)" : "rgba(34,197,94,0.05)") 
                        : direction === 'down' 
                        ? (isHovered ? "rgba(239,68,68,0.1)" : "rgba(239,68,68,0.05)") 
                        : (isHovered ? "rgba(107,114,128,0.1)" : "rgba(255,255,255,0.9)");

                      return (
                        <ReferenceLine
                          key={`break-${breakPoint.index}`}
                          x={breakPoint.index}
                          stroke={isHovered ? "#b91c1c" : "#dc2626"}
                          strokeDasharray="5 5"
                          strokeWidth={isHovered ? 3 : 2}
                          label={showBreakLabels ? {
                            content: (props) => {
                              // Get the chart dimensions and position the label properly
                              const chartHeight = props.viewBox?.height || 300;
                              const chartWidth = props.viewBox?.width || 600;
                              // Use the coordinate prop for x position (this gives us the actual position of the reference line)
                              const x = props.coordinate || props.viewBox?.x || 0;
                              // Position label in the middle of the chart vertically
                              const y = (props.viewBox?.y || 0) + (chartHeight / 2) - 40;
                              
                              return (
                                <g 
                                  style={{ cursor: 'pointer' }}
                                  onMouseEnter={() => setHoveredBreak(breakPoint)}
                                  onMouseLeave={() => setHoveredBreak(null)}
                                  onClick={() => setSelectedBreak(breakPoint)}
                                >
                                  {/* Background for better readability */}
                                  <rect
                                    x={x - 5}
                                    y={y - 15}
                                    width={220}
                                    height={isHovered ? 35 : 20}
                                    fill={bgColor}
                                    stroke={isHovered ? hoverColor : labelColor}
                                    strokeWidth="1"
                                    rx="4"
                                  />
                                  {/* Text label */}
                                  <text
                                    x={x}
                                    y={y}
                                    fill={isHovered ? hoverColor : labelColor}
                                    fontSize="11px"
                                    fontWeight="bold"
                                    textAnchor="start"
                                  >
                                    {`Break ${breakIndex}${formattedDate ? ` - ${formattedDate}` : ''}`}
                                  </text>
                                  {/* Click hint */}
                                  {isHovered && (
                                    <text
                                      x={x}
                                      y={y + 15}
                                      fill="#666"
                                      fontSize="9px"
                                      textAnchor="start"
                                    >
                                      Click for details
                                    </text>
                                  )}
                                </g>
                              );
                            }
                          } : undefined}
                        />
                      );
                    })}
                    {/* Enhanced break points as interactive scatter dots */}
                    {showBreakDirections && visibleBreaks.map((breakPoint, index) => {
                      const dataPoint = fullChartData[breakPoint.index];
                      const direction = breakPoint.direction || 'unknown';
                      const isHovered = hoveredBreak?.index === breakPoint.index;
                      const directionColor = direction === 'up' ? '#22c55e' :
                                           direction === 'down' ? '#ef4444' : '#dc2626';

                      return dataPoint ? (
                        <Scatter
                          key={`scatter-${breakPoint.index}`}
                          data={[{
                            x: breakPoint.index,
                            y: dataPoint.value
                          }]}
                          fill={isHovered ? directionColor : directionColor}
                          stroke={isHovered ? "#000" : "none"}
                          strokeWidth={isHovered ? 2 : 0}
                          shape={direction === 'up' ? 'triangle' : direction === 'down' ? 'triangleDown' : 'circle'}
                          onMouseEnter={() => setHoveredBreak(breakPoint)}
                          onMouseLeave={() => setHoveredBreak(null)}
                          onClick={() => setSelectedBreak(breakPoint)}
                          style={{ cursor: 'pointer' }}
                        />
                      ) : null;
                    })}
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {/* Legend */}
              <div className="flex flex-wrap items-center justify-center gap-4 mt-4 text-sm">
                <div className="flex items-center gap-2">
                  <div className="w-4 h-0.5 bg-blue-600"></div>
                  <span>Time Series</span>
                </div>
                <div className="flex items-center gap-2">
                  <div className="w-4 h-0.5 border-t-2 border-dashed border-red-600"></div>
                  <span>Break Lines</span>
                </div>
                {visibleBreaks.length > 0 && showBreakDirections && (
                  <>
                    <div className="flex items-center gap-2">
                      <div className="w-0 h-0 border-l-2 border-r-2 border-b-4 border-transparent border-b-green-500"></div>
                      <span>Upward Break</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="w-0 h-0 border-l-2 border-r-2 border-t-4 border-transparent border-t-red-500"></div>
                      <span>Downward Break</span>
                    </div>
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 rounded-full bg-red-600"></div>
                      <span>Unknown Direction</span>
                    </div>
                  </>
                )}
              </div>
          </CardContent>
          </Card>
          {/* Selected Break Details (click a yellow box on chart) */}
          {selectedBreak && (
            <Card>
              <CardHeader>
                <div className="flex justify-between items-start">
                  <div>
                    <CardTitle className="flex items-center gap-2">
                      <Calendar className="h-4 w-4" />
                      Break Details
                    </CardTitle>
                    <CardDescription>
                      {selectedBreak.date ? `Date: ${selectedBreak.date}` : `Index: ${selectedBreak.index}`}
                    </CardDescription>
                  </div>
                  <Badge variant={selectedBreak.confidence > 0.9 ? 'default' : 'secondary'}>
                    {(selectedBreak.confidence * 100).toFixed(1)}% confidence
                  </Badge>
                </div>
              </CardHeader>
              <CardContent className="space-y-4">
                <div className="grid grid-cols-2 md:grid-cols-4 gap-4">
                  <div>
                    <div className="text-sm text-muted-foreground">Direction</div>
                    <div className="font-medium capitalize">{selectedBreak.direction || 'Unknown'}</div>
                  </div>
                  <div>
                    <div className="text-sm text-muted-foreground">Magnitude</div>
                    <div className="font-medium">{selectedBreak.magnitude != null ? selectedBreak.magnitude.toFixed(3) : 'N/A'}</div>
                  </div>
                  <div>
                    <div className="text-sm text-muted-foreground">Index</div>
                    <div className="font-medium">{selectedBreak.index}</div>
                  </div>
                  <div>
                    <div className="text-sm text-muted-foreground">Date</div>
                    <div className="font-medium text-xs">{selectedBreak.date || 'Unknown'}</div>
                  </div>
                </div>
                {selectedBreak.statistics && Object.keys(selectedBreak.statistics).length > 0 && (
                  <div className="p-3 bg-muted rounded-lg">
                    <h5 className="text-sm font-medium mb-2">Statistical Details</h5>
                    <div className="space-y-2 text-xs max-h-32 overflow-y-auto">
                      {Object.entries(selectedBreak.statistics).map(([key, value]) => (
                        <div key={key} className="flex flex-col sm:flex-row sm:items-center gap-1">
                          <span className="text-muted-foreground font-medium">{key.replace(/_/g, ' ')}:</span>
                          <span className="font-mono text-xs break-all">{typeof value === 'number' ? value.toFixed(3) : String(value)}</span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </CardContent>
            </Card>
          )}
      </div>


      {/* Break Details Modal (click yellow badge) */}
      <Dialog open={!!selectedBreak} onOpenChange={(open) => { if (!open) setSelectedBreak(null); }}>
        <DialogContent className="sm:max-w-2xl max-h-[80vh] overflow-y-auto">
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <Calendar className="h-4 w-4" />
              Break Details
            </DialogTitle>
            <DialogDescription>Information about the selected break</DialogDescription>
          </DialogHeader>
          {selectedBreak && (
            <div className="space-y-6">
              <div className="grid grid-cols-2 lg:grid-cols-3 gap-4">
                <div>
                  <div className="text-sm text-muted-foreground">Index</div>
                  <div className="font-medium">{selectedBreak.index}</div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">Date</div>
                  <div className="font-medium text-xs">{selectedBreak.date || 'Unknown'}</div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">Confidence</div>
                  <div className="font-medium">{(selectedBreak.confidence * 100).toFixed(1)}%</div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">Direction</div>
                  <div className="font-medium capitalize flex items-center gap-1">
                    <span className={`w-2 h-2 rounded-full ${
                      selectedBreak.direction === 'up' ? 'bg-green-500' : 
                      selectedBreak.direction === 'down' ? 'bg-red-500' : 'bg-gray-500'
                    }`}></span>
                    {selectedBreak.direction || 'Unknown'}
                  </div>
                </div>
                <div className="col-span-2">
                  <div className="text-sm text-muted-foreground">Magnitude</div>
                  <div className="font-medium">{selectedBreak.magnitude != null ? selectedBreak.magnitude.toFixed(3) : 'N/A'}</div>
                </div>
              </div>

              {selectedBreak.statistics && Object.keys(selectedBreak.statistics).length > 0 && (
                <div className="p-4 bg-muted/50 rounded-lg">
                  <h5 className="text-sm font-medium mb-3">Statistical Details</h5>
                  <div className="space-y-3 max-h-48 overflow-y-auto">
                    {Object.entries(selectedBreak.statistics).map(([key, value]) => (
                      <div key={key} className="flex flex-col gap-1">
                        <div className="text-xs font-medium text-muted-foreground uppercase tracking-wide">
                          {key.replace(/_/g, ' ')}
                        </div>
                        <div className="font-mono text-sm bg-white dark:bg-gray-800 px-2 py-1 rounded border break-all">
                          {typeof value === 'number' ? value.toFixed(6) : String(value)}
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {/* LLM-Enhanced AI Explanation for this break */}
              {(() => {
                // Find the break index in the original breaks array to match explanations
                const breakPositionInOriginalArray = result.breaks.findIndex(bp => bp.index === selectedBreak.index);
                let explanation = null;
                
                // Look for explanation using the break's position in the array (0-based indexing)
                if (result.explanations && breakPositionInOriginalArray >= 0) {
                  explanation = result.explanations[breakPositionInOriginalArray];
                }
                
                // Show explanation if available, otherwise show appropriate message
                if (explanation) {
                  return (
                    <div className="p-4 bg-gradient-to-r from-green-50 to-blue-50 dark:from-green-950/30 dark:to-blue-950/30 rounded-lg border border-green-200 dark:border-green-800">
                      <h5 className="text-sm font-medium mb-3 flex items-center gap-2 text-green-800 dark:text-green-200">
                        <MessageSquare className="h-4 w-4" /> 
                        LLM-Enhanced Break Analysis
                      </h5>
                      <div className="text-sm text-green-700 dark:text-green-300 leading-relaxed">
                        <div className="whitespace-pre-wrap break-words">
                          {explanation}
                        </div>
                      </div>
                    </div>
                  );
                } else if (result.llm_error) {
                  return (
                    <Alert variant="destructive" className="mt-4">
                      <MessageSquare className="h-4 w-4" />
                      <AlertDescription>
                        <div className="space-y-2">
                          <p className="font-medium">LLM Explanation Failed</p>
                          <p className="text-sm">Provider: {result.llm_error.provider}</p>
                          <p className="text-sm break-words">Error: {result.llm_error.message}</p>
                        </div>
                      </AlertDescription>
                    </Alert>
                  );
                } else {
                  return (
                    <div className="p-4 bg-muted/50 rounded-lg border border-dashed">
                      <div className="flex items-center gap-2 text-muted-foreground">
                        <MessageSquare className="h-4 w-4" />
                        <span className="text-sm">LLM explanations were not requested or are not available for this analysis.</span>
                      </div>
                    </div>
                  );
                }
              })()}
            </div>
          )}
        </DialogContent>
      </Dialog>

      {/* Metadata section removed per requirements */}
    </div>
  );
};

export default ResultsVisualization;
